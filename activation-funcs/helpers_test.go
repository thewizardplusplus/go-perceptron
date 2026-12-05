package activationFuncs_test

import (
	"math"
	"reflect"
	"testing"

	"github.com/stretchr/testify/assert"
	perceptron "github.com/thewizardplusplus/go-perceptron"
)

type namedFloat64 float64

func assertValue[ValueType perceptron.ValueConstraint](
	test *testing.T,
	expected ValueType,
	actual ValueType,
) {
	test.Helper()

	switch {
	case math.IsNaN(float64(expected)):
		assert.True(test, math.IsNaN(float64(actual)), "expected NaN, got %v", actual)

	case expected == 0 || math.IsInf(float64(expected), 0):
		assert.Equal(test, expected, actual)

	default:
		var tolerance float64
		switch reflect.TypeFor[ValueType]().Kind() {
		case reflect.Float32:
			tolerance = 1e-6

		case reflect.Float64:
			tolerance = 1e-14
		}

		assert.InEpsilon(test, float64(expected), float64(actual), tolerance)
	}
}
