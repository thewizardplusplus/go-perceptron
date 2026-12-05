package activationFuncs_test

import (
	"math"
	"reflect"
	"testing"

	"github.com/samber/mo"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"
	perceptron "github.com/thewizardplusplus/go-perceptron"
	activationFuncs "github.com/thewizardplusplus/go-perceptron/activation-funcs"
	perceptronMocks "github.com/thewizardplusplus/go-perceptron/mocks/github.com/thewizardplusplus/go-perceptron"
)

func TestNewHeaviside(test *testing.T) {
	testNewHeaviside[float64](test)
	testNewHeaviside[float32](test)
	testNewHeaviside[namedFloat64](test)
}

func testNewHeaviside[ValueType perceptron.ValueConstraint](test *testing.T) {
	test.Helper()

	test.Run(reflect.TypeFor[ValueType]().String(), func(test *testing.T) {
		for _, testCase := range []struct {
			name          string
			mode          activationFuncs.ZeroMode
			expectedZero  ValueType
			expectedError string
		}{
			// success
			{
				name:          "success/left mode",
				mode:          activationFuncs.LeftHandZeroMode,
				expectedZero:  0,
				expectedError: "",
			},
			{
				name:          "success/right mode",
				mode:          activationFuncs.RightHandZeroMode,
				expectedZero:  1,
				expectedError: "",
			},
			{
				name:          "success/mean mode",
				mode:          activationFuncs.MeanZeroMode,
				expectedZero:  0.5,
				expectedError: "",
			},

			// error
			{
				name:          "error/unknown mode",
				mode:          3,
				expectedZero:  0,
				expectedError: "unexpected Heaviside zero mode: 3",
			},
			{
				name:          "error/negative mode",
				mode:          -1,
				expectedZero:  0,
				expectedError: "unexpected Heaviside zero mode: -1",
			},
		} {
			test.Run(testCase.name, func(test *testing.T) {
				activationFunc, err :=
					activationFuncs.NewHeaviside(activationFuncs.HeavisideOptions[ValueType]{
						ZeroMode:                  testCase.mode,
						ConstantSurrogateGradient: 0.25,
						SurrogateGradientSource:   mo.None[activationFuncs.SurrogateGradientSource[ValueType]](),
					})

				if testCase.expectedError != "" {
					assert.Empty(test, activationFunc)
					assert.EqualError(test, err, testCase.expectedError)

					return
				}

				require.NoError(test, err)

				assertValue(test, testCase.expectedZero, activationFunc.Apply(0))
				assertValue(test, 0.25, activationFunc.ApplyDerivative(2))
			})
		}
	})
}

func TestHeaviside_Apply(test *testing.T) {
	testHeaviside_Apply[float64](test)
	testHeaviside_Apply[float32](test)
	testHeaviside_Apply[namedFloat64](test)
}

func testHeaviside_Apply[ValueType perceptron.ValueConstraint](test *testing.T) {
	test.Helper()

	test.Run(reflect.TypeFor[ValueType]().String(), func(test *testing.T) {
		for _, testCase := range []struct {
			name         string
			mode         activationFuncs.ZeroMode
			expectedZero ValueType
		}{
			{
				name:         "left mode",
				mode:         activationFuncs.LeftHandZeroMode,
				expectedZero: 0,
			},
			{
				name:         "right mode",
				mode:         activationFuncs.RightHandZeroMode,
				expectedZero: 1,
			},
			{
				name:         "mean mode",
				mode:         activationFuncs.MeanZeroMode,
				expectedZero: 0.5,
			},
		} {
			test.Run(testCase.name, func(test *testing.T) {
				activationFunc, err :=
					activationFuncs.NewHeaviside(activationFuncs.HeavisideOptions[ValueType]{
						ZeroMode:                  testCase.mode,
						ConstantSurrogateGradient: 0,
						SurrogateGradientSource:   mo.None[activationFuncs.SurrogateGradientSource[ValueType]](),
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
						expected: 0,
					},
					{
						name:     "zero",
						value:    0,
						expected: testCase.expectedZero,
					},
					{
						name:     "negative zero",
						value:    ValueType(math.Copysign(0, -1)),
						expected: testCase.expectedZero,
					},
					{
						name:     "positive",
						value:    2,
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
					test.Run(inputCase.name, func(test *testing.T) {
						actual := activationFunc.Apply(inputCase.value)

						assertValue(test, inputCase.expected, actual)
					})
				}
			})
		}
	})
}

func TestHeaviside_ApplyDerivative(test *testing.T) {
	testHeaviside_ApplyDerivative[float64](test)
	testHeaviside_ApplyDerivative[float32](test)
	testHeaviside_ApplyDerivative[namedFloat64](test)
}

func testHeaviside_ApplyDerivative[ValueType perceptron.ValueConstraint](test *testing.T) {
	test.Helper()

	test.Run(reflect.TypeFor[ValueType]().String(), func(test *testing.T) {
		for _, testCase := range []struct {
			name              string
			constantGradient  ValueType
			useGradientSource bool
		}{
			{
				name:              "constant gradient",
				constantGradient:  0.25,
				useGradientSource: false,
			},
			{
				name:              "negative constant gradient",
				constantGradient:  -0.5,
				useGradientSource: false,
			},
			{
				name:              "NaN constant gradient",
				constantGradient:  ValueType(math.NaN()),
				useGradientSource: false,
			},
			{
				name:              "infinite constant gradient",
				constantGradient:  ValueType(math.Inf(1)),
				useGradientSource: false,
			},
			{
				name:              "gradient source takes precedence",
				constantGradient:  0.25,
				useGradientSource: true,
			},
		} {
			test.Run(testCase.name, func(test *testing.T) {
				for _, inputCase := range []struct {
					name  string
					value ValueType
				}{
					{
						name:  "negative",
						value: -2,
					},
					{
						name:  "zero",
						value: 0,
					},
					{
						name:  "negative zero",
						value: ValueType(math.Copysign(0, -1)),
					},
					{
						name:  "positive",
						value: 2,
					},
					{
						name:  "negative infinity",
						value: ValueType(math.Inf(-1)),
					},
					{
						name:  "positive infinity",
						value: ValueType(math.Inf(1)),
					},
					{
						name:  "NaN",
						value: ValueType(math.NaN()),
					},
				} {
					test.Run(inputCase.name, func(test *testing.T) {
						options := activationFuncs.HeavisideOptions[ValueType]{
							ZeroMode:                  activationFuncs.MeanZeroMode,
							ConstantSurrogateGradient: testCase.constantGradient,
						}
						if testCase.useGradientSource {
							gradientSource := perceptronMocks.NewMockActivationFunc[ValueType](test)
							gradientSource.EXPECT().
								ApplyDerivative(mock.MatchedBy(func(value ValueType) bool {
									expected := inputCase.value
									sameValue := value == expected ||
										(math.IsNaN(float64(value)) && math.IsNaN(float64(expected)))
									return sameValue &&
										// check the sign explicitly for +0 and -0, since equality treats them as equal
										math.Signbit(float64(value)) == math.Signbit(float64(expected))
								})).
								Return(0.75).
								Once()

							options.SurrogateGradientSource =
								mo.Some[activationFuncs.SurrogateGradientSource[ValueType]](gradientSource)
						}

						activationFunc, err := activationFuncs.NewHeaviside(options)
						require.NoError(test, err)

						actual := activationFunc.ApplyDerivative(inputCase.value)

						expected := testCase.constantGradient
						if testCase.useGradientSource {
							expected = 0.75
						} else if math.IsNaN(float64(inputCase.value)) {
							expected = ValueType(math.NaN())
						}

						assertValue(test, expected, actual)
					})
				}
			})
		}
	})
}
