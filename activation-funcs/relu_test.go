package activationFuncs_test

import (
	"math"
	"reflect"
	"testing"

	"github.com/samber/mo"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	perceptron "github.com/thewizardplusplus/go-perceptron"
	activationFuncs "github.com/thewizardplusplus/go-perceptron/activation-funcs"
)

func TestNewReLU(test *testing.T) {
	testNewReLU[float64](test)
	testNewReLU[float32](test)
	testNewReLU[namedFloat64](test)
}

func testNewReLU[ValueType perceptron.ValueConstraint](test *testing.T) {
	test.Helper()

	test.Run(reflect.TypeFor[ValueType]().String(), func(test *testing.T) {
		for _, testCase := range []struct {
			name                   string
			options                activationFuncs.ReLUOptions[ValueType]
			expectedZeroDerivative ValueType
			expectedError          string
		}{
			// success

			// success / ReLU
			{
				name: "success/ReLU",
				options: activationFuncs.ReLUOptions[ValueType]{
					NegativeSlope:      0,
					ZeroDerivativeMode: activationFuncs.LeftHandZeroDerivativeMode,
				},
				expectedZeroDerivative: 0,
				expectedError:          "",
			},

			// success / Leaky ReLU
			{
				name: "success/Leaky ReLU/left hand mode",
				options: activationFuncs.ReLUOptions[ValueType]{
					NegativeSlope:      0.25,
					ZeroDerivativeMode: activationFuncs.LeftHandZeroDerivativeMode,
				},
				expectedZeroDerivative: 0.25,
				expectedError:          "",
			},
			{
				name: "success/Leaky ReLU/right hand mode",
				options: activationFuncs.ReLUOptions[ValueType]{
					NegativeSlope:      0.25,
					ZeroDerivativeMode: activationFuncs.RightHandZeroDerivativeMode,
				},
				expectedZeroDerivative: 1,
				expectedError:          "",
			},
			{
				name: "success/Leaky ReLU/mean mode",
				options: activationFuncs.ReLUOptions[ValueType]{
					NegativeSlope:      0.25,
					ZeroDerivativeMode: activationFuncs.MeanZeroDerivativeMode,
				},
				expectedZeroDerivative: 0.625,
				expectedError:          "",
			},
			{
				name: "success/Leaky ReLU/custom mode",
				options: activationFuncs.ReLUOptions[ValueType]{
					NegativeSlope:        0.25,
					ZeroDerivativeMode:   activationFuncs.CustomZeroDerivativeMode,
					CustomZeroDerivative: mo.Some(ValueType(0.75)),
				},
				expectedZeroDerivative: 0.75,
				expectedError:          "",
			},

			// success / Identity
			{
				name: "success/Identity",
				options: activationFuncs.ReLUOptions[ValueType]{
					NegativeSlope:      1,
					ZeroDerivativeMode: activationFuncs.LeftHandZeroDerivativeMode,
				},
				expectedZeroDerivative: 1,
				expectedError:          "",
			},

			// error

			// error / slope
			{
				name: "error/slope/negative slope",
				options: activationFuncs.ReLUOptions[ValueType]{
					NegativeSlope: -0.1,
				},
				expectedError: "negative slope is out of range",
			},
			{
				name: "error/slope/slope above one",
				options: activationFuncs.ReLUOptions[ValueType]{
					NegativeSlope: 1.1,
				},
				expectedError: "negative slope is out of range",
			},
			{
				name: "error/slope/negative infinite slope",
				options: activationFuncs.ReLUOptions[ValueType]{
					NegativeSlope: ValueType(math.Inf(-1)),
				},
				expectedError: "negative slope is out of range",
			},
			{
				name: "error/slope/positive infinite slope",
				options: activationFuncs.ReLUOptions[ValueType]{
					NegativeSlope: ValueType(math.Inf(1)),
				},
				expectedError: "negative slope is out of range",
			},
			{
				name: "error/slope/NaN slope",
				options: activationFuncs.ReLUOptions[ValueType]{
					NegativeSlope: ValueType(math.NaN()),
				},
				expectedError: "negative slope is out of range",
			},

			// error / mode
			{
				name: "error/mode/invalid mode -1",
				options: activationFuncs.ReLUOptions[ValueType]{
					ZeroDerivativeMode: -1,
				},
				expectedError: "unexpected ReLU derivative mode: -1",
			},
			{
				name: "error/mode/invalid mode 4",
				options: activationFuncs.ReLUOptions[ValueType]{
					ZeroDerivativeMode: 4,
				},
				expectedError: "unexpected ReLU derivative mode: 4",
			},

			// error / zero derivative
			{
				name: "error/zero derivative/missing custom derivative",
				options: activationFuncs.ReLUOptions[ValueType]{
					ZeroDerivativeMode: activationFuncs.CustomZeroDerivativeMode,
				},
				expectedError: "zero derivative is required for the custom ReLU derivative mode",
			},
			{
				name: "error/zero derivative/custom below slope",
				options: activationFuncs.ReLUOptions[ValueType]{
					NegativeSlope:        0.25,
					ZeroDerivativeMode:   activationFuncs.CustomZeroDerivativeMode,
					CustomZeroDerivative: mo.Some(ValueType(0.125)),
				},
				expectedError: "zero derivative is out of range",
			},
			{
				name: "error/zero derivative/custom above one",
				options: activationFuncs.ReLUOptions[ValueType]{
					NegativeSlope:        0.25,
					ZeroDerivativeMode:   activationFuncs.CustomZeroDerivativeMode,
					CustomZeroDerivative: mo.Some(ValueType(1.125)),
				},
				expectedError: "zero derivative is out of range",
			},
			{
				name: "error/zero derivative/custom negative infinity",
				options: activationFuncs.ReLUOptions[ValueType]{
					NegativeSlope:        0.25,
					ZeroDerivativeMode:   activationFuncs.CustomZeroDerivativeMode,
					CustomZeroDerivative: mo.Some(ValueType(math.Inf(-1))),
				},
				expectedError: "zero derivative is out of range",
			},
			{
				name: "error/zero derivative/custom positive infinity",
				options: activationFuncs.ReLUOptions[ValueType]{
					NegativeSlope:        0.25,
					ZeroDerivativeMode:   activationFuncs.CustomZeroDerivativeMode,
					CustomZeroDerivative: mo.Some(ValueType(math.Inf(1))),
				},
				expectedError: "zero derivative is out of range",
			},
			{
				name: "error/zero derivative/custom NaN",
				options: activationFuncs.ReLUOptions[ValueType]{
					NegativeSlope:        0.25,
					ZeroDerivativeMode:   activationFuncs.CustomZeroDerivativeMode,
					CustomZeroDerivative: mo.Some(ValueType(math.NaN())),
				},
				expectedError: "zero derivative is out of range",
			},
		} {
			test.Run(testCase.name, func(test *testing.T) {
				activationFunc, err := activationFuncs.NewReLU(testCase.options)

				if testCase.expectedError != "" {
					assert.Empty(test, activationFunc)
					assert.EqualError(test, err, testCase.expectedError)

					return
				}

				require.NoError(test, err)

				assertValue(test, -2*testCase.options.NegativeSlope, activationFunc.Apply(-2))
				assertValue(test, testCase.expectedZeroDerivative, activationFunc.ApplyDerivative(0))
			})
		}
	})
}

func TestReLU_Apply(test *testing.T) {
	testReLU_Apply[float64](test)
	testReLU_Apply[float32](test)
	testReLU_Apply[namedFloat64](test)
}

func testReLU_Apply[ValueType perceptron.ValueConstraint](test *testing.T) {
	test.Helper()

	test.Run(reflect.TypeFor[ValueType]().String(), func(test *testing.T) {
		for _, testCase := range []struct {
			name                     string
			negativeSlope            ValueType
			negativeExpected         ValueType
			negativeInfinityExpected ValueType
		}{
			{
				name:                     "ReLU",
				negativeSlope:            0,
				negativeExpected:         0,
				negativeInfinityExpected: 0,
			},
			{
				name:                     "Leaky ReLU",
				negativeSlope:            0.25,
				negativeExpected:         -0.5,
				negativeInfinityExpected: ValueType(math.Inf(-1)),
			},
			{
				name:                     "Identity",
				negativeSlope:            1,
				negativeExpected:         -2,
				negativeInfinityExpected: ValueType(math.Inf(-1)),
			},
		} {
			test.Run(testCase.name, func(test *testing.T) {
				activationFunc, err := activationFuncs.NewReLU(activationFuncs.ReLUOptions[ValueType]{
					NegativeSlope:        testCase.negativeSlope,
					ZeroDerivativeMode:   activationFuncs.MeanZeroDerivativeMode,
					CustomZeroDerivative: mo.None[ValueType](),
				})
				require.NoError(test, err)

				for _, inputCase := range []struct {
					name     string
					value    ValueType
					expected ValueType
				}{
					{
						name:     "negative",
						value:    -2,
						expected: testCase.negativeExpected,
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
						value:    2,
						expected: 2,
					},
					{
						name:     "negative infinity",
						value:    ValueType(math.Inf(-1)),
						expected: testCase.negativeInfinityExpected,
					},
					{
						name:     "positive infinity",
						value:    ValueType(math.Inf(1)),
						expected: ValueType(math.Inf(1)),
					},
					{
						name:     "NaN",
						value:    ValueType(math.NaN()),
						expected: ValueType(math.NaN()),
					},
				} {
					test.Run(inputCase.name, func(test *testing.T) {
						actual := activationFunc.Apply(inputCase.value)

						assertValue(test, inputCase.expected, actual)
					})
				}
			})
		}
	})
}

func TestReLU_ApplyDerivative(test *testing.T) {
	testReLU_ApplyDerivative[float64](test)
	testReLU_ApplyDerivative[float32](test)
	testReLU_ApplyDerivative[namedFloat64](test)
}

func testReLU_ApplyDerivative[ValueType perceptron.ValueConstraint](test *testing.T) {
	test.Helper()

	test.Run(reflect.TypeFor[ValueType]().String(), func(test *testing.T) {
		for _, testCase := range []struct {
			name                 string
			negativeSlope        ValueType
			zeroDerivativeMode   activationFuncs.ZeroDerivativeMode
			customZeroDerivative ValueType
			zeroExpected         ValueType
		}{
			// ReLU
			{
				name:                 "ReLU/left hand mode",
				negativeSlope:        0,
				zeroDerivativeMode:   activationFuncs.LeftHandZeroDerivativeMode,
				customZeroDerivative: 0.75,
				zeroExpected:         0,
			},
			{
				name:                 "ReLU/right hand mode",
				negativeSlope:        0,
				zeroDerivativeMode:   activationFuncs.RightHandZeroDerivativeMode,
				customZeroDerivative: 0.75,
				zeroExpected:         1,
			},
			{
				name:                 "ReLU/mean mode",
				negativeSlope:        0,
				zeroDerivativeMode:   activationFuncs.MeanZeroDerivativeMode,
				customZeroDerivative: 0.75,
				zeroExpected:         0.5,
			},
			{
				name:                 "ReLU/custom mode",
				negativeSlope:        0,
				zeroDerivativeMode:   activationFuncs.CustomZeroDerivativeMode,
				customZeroDerivative: 0.75,
				zeroExpected:         0.75,
			},

			// Leaky ReLU
			{
				name:                 "Leaky ReLU/left hand mode",
				negativeSlope:        0.25,
				zeroDerivativeMode:   activationFuncs.LeftHandZeroDerivativeMode,
				customZeroDerivative: 0.75,
				zeroExpected:         0.25,
			},
			{
				name:                 "Leaky ReLU/right hand mode",
				negativeSlope:        0.25,
				zeroDerivativeMode:   activationFuncs.RightHandZeroDerivativeMode,
				customZeroDerivative: 0.75,
				zeroExpected:         1,
			},
			{
				name:                 "Leaky ReLU/mean mode",
				negativeSlope:        0.25,
				zeroDerivativeMode:   activationFuncs.MeanZeroDerivativeMode,
				customZeroDerivative: 0.75,
				zeroExpected:         0.625,
			},
			{
				name:                 "Leaky ReLU/custom mode",
				negativeSlope:        0.25,
				zeroDerivativeMode:   activationFuncs.CustomZeroDerivativeMode,
				customZeroDerivative: 0.75,
				zeroExpected:         0.75,
			},

			// Identity
			{
				name:                 "Identity/left hand mode",
				negativeSlope:        1,
				zeroDerivativeMode:   activationFuncs.LeftHandZeroDerivativeMode,
				customZeroDerivative: 1,
				zeroExpected:         1,
			},
			{
				name:                 "Identity/right hand mode",
				negativeSlope:        1,
				zeroDerivativeMode:   activationFuncs.RightHandZeroDerivativeMode,
				customZeroDerivative: 1,
				zeroExpected:         1,
			},
			{
				name:                 "Identity/mean mode",
				negativeSlope:        1,
				zeroDerivativeMode:   activationFuncs.MeanZeroDerivativeMode,
				customZeroDerivative: 1,
				zeroExpected:         1,
			},
			{
				name:                 "Identity/custom mode",
				negativeSlope:        1,
				zeroDerivativeMode:   activationFuncs.CustomZeroDerivativeMode,
				customZeroDerivative: 1,
				zeroExpected:         1,
			},
		} {
			test.Run(testCase.name, func(test *testing.T) {
				activationFunc, err := activationFuncs.NewReLU(activationFuncs.ReLUOptions[ValueType]{
					NegativeSlope:        testCase.negativeSlope,
					ZeroDerivativeMode:   testCase.zeroDerivativeMode,
					CustomZeroDerivative: mo.Some(testCase.customZeroDerivative),
				})
				require.NoError(test, err)

				for _, inputCase := range []struct {
					name     string
					value    ValueType
					expected ValueType
				}{
					{
						name:     "negative",
						value:    -2,
						expected: testCase.negativeSlope,
					},
					{
						name:     "zero",
						value:    0,
						expected: testCase.zeroExpected,
					},
					{
						name:     "negative zero",
						value:    ValueType(math.Copysign(0, -1)),
						expected: testCase.zeroExpected,
					},
					{
						name:     "positive",
						value:    2,
						expected: 1,
					},
					{
						name:     "negative infinity",
						value:    ValueType(math.Inf(-1)),
						expected: testCase.negativeSlope,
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
					test.Run(inputCase.name, func(test *testing.T) {
						actual := activationFunc.ApplyDerivative(inputCase.value)

						assertValue(test, inputCase.expected, actual)
					})
				}
			})
		}
	})
}
