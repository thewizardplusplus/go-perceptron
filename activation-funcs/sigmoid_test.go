package activationFuncs_test

import (
	"math"
	"reflect"
	"testing"

	perceptron "github.com/thewizardplusplus/go-perceptron"
	activationFuncs "github.com/thewizardplusplus/go-perceptron/activation-funcs"
)

func TestSigmoid_Apply(test *testing.T) {
	testSigmoid_Apply[float64](test)
	testSigmoid_Apply[float32](test)
	testSigmoid_Apply[namedFloat64](test)
}

func testSigmoid_Apply[ValueType perceptron.ValueConstraint](test *testing.T) {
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
				expected: 0.2689414213699951,
			},
			{
				name:     "zero",
				value:    0,
				expected: 0.5,
			},
			{
				name:     "negative zero",
				value:    ValueType(math.Copysign(0, -1)),
				expected: 0.5,
			},
			{
				name:     "positive",
				value:    1,
				expected: 0.7310585786300049,
			},
			{
				name:     "negative tail beyond exponential overflow",
				value:    -710,
				expected: 4.4762862256751298e-309,
			},
			{
				name:     "large negative",
				value:    -1000,
				expected: 0,
			},
			{
				name:     "large positive",
				value:    1000,
				expected: 1,
			},
			{
				name:     "negative infinity",
				value:    ValueType(math.Inf(-1)),
				expected: 0,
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
				var activationFunc activationFuncs.Sigmoid[ValueType]
				actual := activationFunc.Apply(testCase.value)

				assertValue(test, testCase.expected, actual)
			})
		}
	})
}

func TestSigmoid_ApplyDerivative(test *testing.T) {
	testSigmoid_ApplyDerivative[float64](test)
	testSigmoid_ApplyDerivative[float32](test)
	testSigmoid_ApplyDerivative[namedFloat64](test)
}

func testSigmoid_ApplyDerivative[ValueType perceptron.ValueConstraint](test *testing.T) {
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
				expected: 0.19661193324148185,
			},
			{
				name:     "zero",
				value:    0,
				expected: 0.25,
			},
			{
				name:     "negative zero",
				value:    ValueType(math.Copysign(0, -1)),
				expected: 0.25,
			},
			{
				name:     "positive",
				value:    1,
				expected: 0.19661193324148185,
			},
			{
				name:     "negative tail",
				value:    -100,
				expected: 3.720075976020836e-44,
			},
			{
				name:     "positive tail",
				value:    100,
				expected: 3.720075976020836e-44,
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
				var activationFunc activationFuncs.Sigmoid[ValueType]
				actual := activationFunc.ApplyDerivative(testCase.value)

				assertValue(test, testCase.expected, actual)
			})
		}
	})
}
