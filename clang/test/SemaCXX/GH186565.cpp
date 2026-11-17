// RUN: %clang_cc1 -std=c++2b -verify -verify-directives %s

// Explicit object member function templates in a call without an object
// argument, such as S::f(...).

struct S {
  template <class... args> static void f() {}
  template <class... args> void f(this S *, ...) {}
};

void g() { S::f(0); }
// expected-error@-1 {{call to non-static member function without an object argument}}

struct T {
  template <class U = int> void g(this T, int *); // #g-member
  static void g(int *);                            // #g-static

  template <class Self> void h(this Self, int *); // #h-member
  static void h(int *);                           // #h-static

  void i(this T, int);
  static void i(long *);

  template <class U> void j(this T, U);
  static void j(long *);
};

void test(T t) {
  T::g(1);
  // expected-error@-1 {{no matching function for call to 'g'}}
  //   expected-note@#g-static {{candidate function not viable: no known conversion from 'int' to 'int *' for 1st argument}}
  //   expected-note@#g-member {{candidate function template not viable: no known conversion from 'int' to 'int *' for 2nd argument}}
  T::h(1);
  // expected-error@-1 {{no matching function for call to 'h'}}
  //   expected-note@#h-static {{candidate function not viable: no known conversion from 'int' to 'int *' for 1st argument}}
  //   expected-note@#h-member {{candidate template ignored: couldn't infer template argument 'Self'}}
  T::i(0);
  // expected-error@-1 {{call to non-static member function without an object argument}}
  T::j(0);
  // expected-error@-1 {{call to non-static member function without an object argument}}
  T::i(nullptr);
  T::j((long *)nullptr);
  (&T::i)(t, 0);
  (&T::j)(t, 0);
}

namespace non_viable_sorting {
  // Completing a non-viable candidate for display used to shift every
  // parameter after the explicit object parameter by one, which left the
  // last conversion uninitialized when the call supplied a defaulted
  // parameter. Sorting then read it, with or without an object.
  struct S {
    template <class U = int> void f(this S, int *, int, int = 0);
    static void f(int *, int, ...);
    template <class U = int> void g(this S, int *, int, int = 0);
    void g(int *, int, ...);
  };
  template <class U> concept NoObject = requires { U::f(1, 2, 3); };
  template <class U> concept WithObject = requires(U u) { u.g(1, 2, 3); };
  static_assert(!NoObject<S>);
  static_assert(!WithObject<S>);
} // namespace non_viable_sorting

namespace deleted {
  // A deleted function is kept in the AST, but building that call would map
  // the first argument onto the object parameter and then need a default
  // argument the caller already supplied a value for.
  struct S {
    S(int);
    template <class U>
    int f(this S, U, int = sizeof(typename U::missing)) = delete;
    static int f(int *);
  };
  template <class U> concept C = requires { U::f(0, 1); };
  static_assert(!C<S>);
} // namespace deleted

namespace dependent_object_sorting {
  // Deduction leaves the dependent object conversion untouched, so
  // completing this candidate has to initialize it before sorting.
  struct S {
    template <class Self> void g(this Self, int * = nullptr);
    void g(int *);
  };
  template <class T> concept C = requires(T t) { t.g(2); };
  static_assert(!C<S>);
} // namespace dependent_object_sorting
