package perceptron_test

import (
	"reflect"
	"testing"

	"github.com/stretchr/testify/require"
	perceptron "github.com/thewizardplusplus/go-perceptron"
	perceptronMocks "github.com/thewizardplusplus/go-perceptron/mocks/github.com/thewizardplusplus/go-perceptron"
)

func TestActivationFuncWrapper_Apply(test *testing.T) {
	testActivationFuncWrapper_Apply[float64](test)
	testActivationFuncWrapper_Apply[float32](test)
	testActivationFuncWrapper_Apply[namedFloat64](test)
}

func testActivationFuncWrapper_Apply[ValueType perceptron.ValueConstraint](test *testing.T) {
	test.Helper()

	test.Run(reflect.TypeFor[ValueType]().String(), func(test *testing.T) {
		for _, testCase := range []struct {
			name          string
			value         ValueType
			expectedValue ValueType
		}{
			{
				name:          "positive value",
				value:         0.75,
				expectedValue: 0.375,
			},
			{
				name:          "negative value",
				value:         -0.75,
				expectedValue: -0.375,
			},
			{
				name:          "zero value",
				value:         0,
				expectedValue: 1,
			},
		} {
			test.Run(testCase.name, func(test *testing.T) {
				mockActivationFunc := perceptronMocks.NewMockActivationFunc[ValueType](test)
				mockActivationFunc.EXPECT().
					Apply(testCase.value).
					Return(testCase.expectedValue).
					Once()

				wrapper := perceptron.ActivationFuncWrapper[ValueType]{
					FuncValue:           mockActivationFunc.Apply,
					DerivativeFuncValue: mockActivationFunc.ApplyDerivative,
				}
				actualValue := wrapper.Apply(testCase.value)

				require.Equal(test, testCase.expectedValue, actualValue)
			})
		}
	})
}

func TestActivationFuncWrapper_ApplyDerivative(test *testing.T) {
	testActivationFuncWrapper_ApplyDerivative[float64](test)
	testActivationFuncWrapper_ApplyDerivative[float32](test)
	testActivationFuncWrapper_ApplyDerivative[namedFloat64](test)
}

func testActivationFuncWrapper_ApplyDerivative[ValueType perceptron.ValueConstraint](
	test *testing.T,
) {
	test.Helper()

	test.Run(reflect.TypeFor[ValueType]().String(), func(test *testing.T) {
		for _, testCase := range []struct {
			name          string
			value         ValueType
			expectedValue ValueType
		}{
			{
				name:          "positive value",
				value:         0.75,
				expectedValue: 0.375,
			},
			{
				name:          "negative value",
				value:         -0.75,
				expectedValue: -0.375,
			},
			{
				name:          "zero value",
				value:         0,
				expectedValue: 1,
			},
		} {
			test.Run(testCase.name, func(test *testing.T) {
				mockActivationFunc := perceptronMocks.NewMockActivationFunc[ValueType](test)
				mockActivationFunc.EXPECT().
					ApplyDerivative(testCase.value).
					Return(testCase.expectedValue).
					Once()

				wrapper := perceptron.ActivationFuncWrapper[ValueType]{
					FuncValue:           mockActivationFunc.Apply,
					DerivativeFuncValue: mockActivationFunc.ApplyDerivative,
				}
				actualValue := wrapper.ApplyDerivative(testCase.value)

				require.Equal(test, testCase.expectedValue, actualValue)
			})
		}
	})
}
