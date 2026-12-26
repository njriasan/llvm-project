// RUN: %clang_cc1 -std=c++23 -verify -verify-directives %s

namespace t1 {
  template<bool> struct enable_if { typedef void type; };
  template <class T> class Foo {};
  template <class X> constexpr bool check() { return true; }
  template <class X, class Enable = void> struct Bar {};

  namespace param {
    template<class X> void func(Bar<X, typename enable_if<check<X>()>::type>) {} // #t1-param-x
    template<class T> void func(Bar<Foo<T>>) {} // #t1-param-t

    void g() {
      func(Bar<Foo<int>>());
      // expected-error@-1 {{call to 'func' is ambiguous}}
      //   expected-note@#t1-param-x {{candidate function [with X = t1::Foo<int>]}}
      //   expected-note@#t1-param-t {{candidate function [with T = int]}}
      void (*ptr)(Bar<Foo<int>>){func};
      // expected-error@-1 {{address of overloaded function 'func' is ambiguous}}
      //   expected-note@#t1-param-t {{candidate function [with T = int]}}
      //   expected-note@#t1-param-x {{candidate function [with X = t1::Foo<int>]}}
    }
  } // namespace param
  namespace ret {
    template<class X> Bar<X, typename enable_if<check<X>()>::type> func(); // #t1-ret-x
    template<class T> Bar<Foo<T>> func(); // #t1-ret-t

    void g() {
      Bar<Foo<int>> (*ptr)(){func};
      // expected-error@-1 {{address of overloaded function 'func' is ambiguous}}
      //   expected-note@#t1-ret-t {{candidate function [with T = int]}}
      //   expected-note@#t1-ret-x {{candidate function [with X = t1::Foo<int>]}}
    }
  } // namespace ret
  namespace conv {
    struct A {
      template<class X> operator Bar<X, typename enable_if<check<X>()>::type>(); // #t1-conv-x
      template<class T> operator Bar<Foo<T>>(); // #t1-conv-t
    };
    void g() {
      Bar<Foo<int>> x = A();
      // expected-error@-1 {{conversion from 'A' to 'Bar<Foo<int>>' is ambiguous}}
      //   expected-note@#t1-conv-x {{candidate function [with X = t1::Foo<int>]}}
      //   expected-note@#t1-conv-t {{candidate function [with T = int]}}
    }
  } // namespace conv
} // namespace t1

namespace t2 {
  template <bool> struct enable_if;
  template <> struct enable_if<true> {
    typedef int type;
  };
  struct pair {
    template <int = 0> pair(int);
    template <class _U2, enable_if<__is_constructible(int &, _U2)>::type = 0>
    pair(_U2 &&);
  };
  int test_test_i;
  void test() { pair{test_test_i}; }
} // namespace t2

namespace t3 {
  template <class _Tp> void to_address(_Tp);
  template <class _Pointer> auto to_address(_Pointer __p) -> decltype(__p);

  template <class _CharT> struct basic_string_view {
    basic_string_view(_CharT);

    template <class _It> requires requires(_It __i) { to_address(__i); }
    basic_string_view(_It);
  };
  void operatorsv() { basic_string_view(0); }
} // namespace t3

namespace func_pointer {
  template <class> struct __promote {
    using type = float;
  };
  template <class> class complex {};

  namespace ret {
    template <class _Tp> complex<_Tp> pow(const complex<_Tp> &) {};
    template <class _Tp> complex<typename __promote<_Tp>::type> pow(_Tp) = delete;
    complex<float> (*ptr)(const complex<float> &){pow};
  } // namespace ret
  namespace param {
    template <class _Tp> void pow(const complex<_Tp> &, complex<_Tp>) {};
    template <class _Tp> void pow(_Tp, complex<typename __promote<_Tp>::type>) = delete;
    void (*ptr)(const complex<float> &, complex<float>){pow};
  } // namespace param
} // namespace func_pointer

namespace static_vs_nonstatic {
  namespace implicit_obj_param {
    struct A {
      template <class... Args>
        static void f(int a, Args... args) {}
      template <class... Args>
        void f(Args... args) = delete;
    };
    void g(){
      A::f(0);
    }
  } // namespace implicit_obj_param
  namespace explicit_obj_param {
    struct A {
      template <class... Args>
        static void f(int, Args... args) {}
      template <class... Args>
        void f(this A *, Args... args) = delete;
    };
    void g(){
      A::f(0);
    }

    struct B {
      template <class... Args>
        static void f(int, Args... args) {}
      template <class... Args>
        void f(this B &, Args... args) = delete;
    };
    struct C {
      template <class... Args>
        void f(this C &, Args... args) = delete;
      template <class... Args>
        static void f(int, Args... args) {}
    };
    void h(B b, C c) {
      b.f(0);
      c.f(0);
    }

    struct D {
      template <class... Args>
      static void constrained_object(Args *...) = delete;
      template <class... Args>
        requires true
      void constrained_object(this D &, Args *...);

      template <class... Args> void constrained_static(this D &, Args *...) = delete;
      template <class... Args>
        requires(sizeof...(Args) > 0)
      static void constrained_static(Args *...);

      template <class...> static void defaulted_trailing_pack(int, int = 0); // #defaulted-trailing-pack-static
      template <class... Args>
      void defaulted_trailing_pack(this D &, int, Args...) = delete; // #defaulted-trailing-pack-member

      template <class T> static void constrained_no_pack(T *) = delete;
      template <class T>
        requires true
      void constrained_no_pack(this D &, T *);

      template <class... Args> static void trailing_pack_object(int, Args...) = delete;
      template <class...> void trailing_pack_object(this D &, int);

      template <class...>
      static void extra_default(int, int = 0, int = 0); // #extra-default-static
      template <class... Args>
      void extra_default(this D &, int, Args...); // #extra-default-member

      template <class...> struct List {};

      template <class T>
      static void nested_pack(int = 0, List<T> = {}); // #nested-pack-static
      template <class T, class... Args>
      void nested_pack(this D &, List<T, Args...> = {}) = delete; // #nested-pack-member

      // The List argument sits after an empty pack, so it isn't in the list
      // deduction truncated to the number of call arguments.
      template <class T, class... U, class... Args>
      static void supplied_after_pack(Args *..., List<T, U...> = {}) = delete;
      template <class T, class... Args>
      void supplied_after_pack(this D &, Args *..., List<T> = {});

      template <class T, class... U, class... V>
      static void constrained_nested_pack(List<T, U...>, List<T>, V *...) = delete;
      template <class T, class... U, class... V>
        requires true
      void constrained_nested_pack(this D &, List<T, U...>, List<T>, V *...);

      template <class T, class... U, class... V>
        requires true
      void constrained_nested_pack_reversed(this D &, List<T, U...>, List<T>, V *...);
      template <class T, class... U, class... V>
      static void constrained_nested_pack_reversed(List<T, U...>, List<T>, V *...) = delete;

      template <class T, class... Args>
      static void empty_nested_args(T, typename T::template List<>, Args *...) = delete;
      template <class T, class... Args>
        requires true
      void empty_nested_args(this D &, T, typename T::template List<>, Args *...);
    };

    void test_tiebreakers(D d, int *p) {
      d.constrained_object(p);
      d.constrained_object();
      d.constrained_static(p);
      d.defaulted_trailing_pack(0);
      // expected-error@-1 {{call to member function 'defaulted_trailing_pack' is ambiguous}}
      //   expected-note@#defaulted-trailing-pack-static {{candidate function [with $0 = <>]}}
      //   expected-note@#defaulted-trailing-pack-member {{candidate function [with Args = <>] has been explicitly deleted}}
      d.constrained_no_pack(p);
      d.trailing_pack_object(0);
      d.extra_default(0);
      // expected-error@-1 {{call to member function 'extra_default' is ambiguous}}
      //   expected-note@#extra-default-static {{candidate function [with $0 = <>]}}
      //   expected-note@#extra-default-member {{candidate function [with Args = <>]}}
      d.nested_pack<int>();
      // expected-error@-1 {{call to member function 'nested_pack' is ambiguous}}
      //   expected-note@#nested-pack-static {{candidate function [with T = int]}}
      //   expected-note@#nested-pack-member {{candidate function [with T = int, Args = <>] has been explicitly deleted}}
      d.supplied_after_pack(D::List<int>{});
      d.constrained_nested_pack(D::List<int>{}, D::List<int>{}, p);
      d.constrained_nested_pack_reversed(D::List<int>{}, D::List<int>{}, p);
      d.empty_nested_args(d, D::List<>{}, p);
    }
  } // namespace explicit_obj_param
} // namespace static_vs_nonstatic

namespace incomplete_on_sugar {
  template <unsigned P, class T> void f(T[P]) = delete;
  template <unsigned P> void f(int[][P]);
  void test() {
    int array[1][8];
    f<8>(array);
  }
} // namespace incomplete_on_sugar

namespace reversed_tiebreakers {
  // Deduction reverses a rewritten operator== candidate, and the tie-breakers
  // have to reverse it too. Comparing declaration order paired X against Y,
  // which let the nested pack hand the call to the reversed candidate and
  // kept the constraint from deciding an otherwise identical pair.
  template <class...> struct Y {};
  template <class...> struct X {
    template <class A1, class A2, class... As, class B1, class... Bs>
    constexpr bool operator==(this X<A1, A2, As...>, Y<B1, Bs...>) {
      return true;
    }
  };
  template <class A1, class A2, class... As, class B1, class... Bs>
  constexpr bool operator==(Y<B1, Bs...>, X<A1, A2, As...>) {
    return false;
  }
  static_assert(X<int, char>{} == Y<int, char>{});

  template <class...> struct P {};
  template <class...> struct Q {};
  template <class T, class U> constexpr bool operator==(P<T>, Q<U>) {
    return true;
  }
  template <class T, class U>
    requires true
  constexpr bool operator==(Q<U>, P<T>) {
    return false;
  }
  static_assert(!(P<int>{} == Q<char>{}));
} // namespace reversed_tiebreakers
