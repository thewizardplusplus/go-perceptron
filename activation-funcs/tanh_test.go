package activationFuncs_test

import (
	"math"
	"reflect"
	"testing"

	perceptron "github.com/thewizardplusplus/go-perceptron"
	activationFuncs "github.com/thewizardplusplus/go-perceptron/activation-funcs"
)

func TestTanh_Apply(test *testing.T) {
	testTanh_Apply[float64](test)
	testTanh_Apply[float32](test)
	testTanh_Apply[namedFloat64](test)
}

func testTanh_Apply[ValueType perceptron.ValueConstraint](test *testing.T) {
	test.Helper()

	test.Run(reflect.TypeFor[ValueType]().String(), func(test *testing.T) {
		for _, testCase := range []struct {
			name     string
			value    ValueType
			expected ValueType
		}{
			{
				name:     "negative",
				value:    -1,
				expected: -0.7615941559557649,
			},
			{
				name:     "zero",
				value:    0,
				expected: 0,
			},
			{
				name:     "negative zero",
				value:    ValueType(math.Copysign(0, -1)),
				expected: 0,
			},
			{
				name:     "positive",
				value:    1,
				expected: 0.7615941559557649,
			},
			{
				name:     "large negative",
				value:    -1000,
				expected: -1,
			},
			{
				name:     "large positive",
				value:    1000,
				expected: 1,
			},
			{
				name:     "negative infinity",
				value:    ValueType(math.Inf(-1)),
				expected: -1,
			},
			{
				name:     "positive infinity",
				value:    ValueType(math.Inf(1)),
				expected: 1,
			},
			{
				name:     "NaN",
				value:    ValueType(math.NaN()),
				expected: ValueType(math.NaN()),
			},
		} {
			test.Run(testCase.name, func(test *testing.T) {
				var activationFunc activationFuncs.Tanh[ValueType]
				actual := activationFunc.Apply(testCase.value)

				assertValue(test, testCase.expected, actual)
			})
		}
	})
}

func TestTanh_ApplyDerivative(test *testing.T) {
	testTanh_ApplyDerivative[float64](test)
	testTanh_ApplyDerivative[float32](test)
	testTanh_ApplyDerivative[namedFloat64](test)
}

func testTanh_ApplyDerivative[ValueType perceptron.ValueConstraint](test *testing.T) {
	test.Helper()

	test.Run(reflect.TypeFor[ValueType]().String(), func(test *testing.T) {
		for _, testCase := range []struct {
			name     string
			value    ValueType
			expected ValueType
		}{
			{
				name:     "negative",
				value:    -1,
				expected: 0.4199743416140261,
			},
			{
				name:     "zero",
				value:    0,
				expected: 1,
			},
			{
				name:     "negative zero",
				value:    ValueType(math.Copysign(0, -1)),
				expected: 1,
			},
			{
				name:     "positive",
				value:    1,
				expected: 0.4199743416140261,
			},
			{
				name:     "negative tail",
				value:    -100,
				expected: 5.53558610694695e-87,
			},
			{
				name:     "negative tail representable in float32",
				value:    -20,
				expected: 1.6993417021166355e-17,
			},
			{
				name:     "positive tail",
				value:    100,
				expected: 5.53558610694695e-87,
			},
			{
				name:     "positive tail representable in float32",
				value:    20,
				expected: 1.6993417021166355e-17,
			},
			{
				name:     "large negative",
				value:    -1000,
				expected: 0,
			},
			{
				name:     "large positive",
				value:    1000,
				expected: 0,
			},
			{
				name:     "negative infinity",
				value:    ValueType(math.Inf(-1)),
				expected: 0,
			},
			{
				name:     "positive infinity",
				value:    ValueType(math.Inf(1)),
				expected: 0,
			},
			{
				name:     "NaN",
				value:    ValueType(math.NaN()),
				expected: ValueType(math.NaN()),
			},
		} {
			test.Run(testCase.name, func(test *testing.T) {
				var activationFunc activationFuncs.Tanh[ValueType]
				actual := activationFunc.ApplyDerivative(testCase.value)

				assertValue(test, testCase.expected, actual)
			})
		}
	})
}
