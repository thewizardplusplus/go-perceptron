package perceptron

import (
	"errors"
	"fmt"
	"slices"
)

type Neuron[ValueType ValueConstraint] interface {
	InputCount() int
	PropagateForward(inputs []ValueType) (outputValue ValueType, weightedSum ValueType)
}

type NeuronFactoryParams[ValueType ValueConstraint] struct {
	InputCount        int
	ActivationFunc    ActivationFunc[ValueType]
	WeightInitializer WeightInitializer[ValueType]
	InitWeightParams  InitWeightParams
}

type NeuronFactory[ValueType ValueConstraint] func(
	params NeuronFactoryParams[ValueType],
) (Neuron[ValueType], error)

var _ Neuron[DefaultValueType] = BaseNeuron[DefaultValueType]{}

type BaseNeuron[ValueType ValueConstraint] struct {
	weights        []ValueType
	bias           ValueType
	activationFunc ActivationFunc[ValueType]
}

type NewBaseNeuronParams[ValueType ValueConstraint] struct {
	Weights        []ValueType
	Bias           ValueType
	ActivationFunc ActivationFunc[ValueType]
}

func NewBaseNeuron[ValueType ValueConstraint](
	params NewBaseNeuronParams[ValueType],
) (BaseNeuron[ValueType], error) {
	if len(params.Weights) == 0 {
		return BaseNeuron[ValueType]{}, errors.New("weights are required")
	}

	return BaseNeuron[ValueType]{
		weights:        slices.Clone(params.Weights),
		bias:           params.Bias,
		activationFunc: params.ActivationFunc,
	}, nil
}

var _ NeuronFactory[DefaultValueType] = func(
	params NeuronFactoryParams[DefaultValueType],
) (Neuron[DefaultValueType], error) {
	return InitBaseNeuron(params)
}

func InitBaseNeuron[ValueType ValueConstraint](
	params NeuronFactoryParams[ValueType],
) (BaseNeuron[ValueType], error) {
	neuron, err := NewBaseNeuron(NewBaseNeuronParams[ValueType]{
		Weights:        make([]ValueType, params.InputCount),
		Bias:           0,
		ActivationFunc: params.ActivationFunc,
	})
	if err != nil {
		return BaseNeuron[ValueType]{}, fmt.Errorf("unable to create a new neuron: %w", err)
	}

	for index := range neuron.weights {
		neuron.weights[index] = params.WeightInitializer.InitWeight(params.InitWeightParams)
	}

	return neuron, nil
}

func (neuron BaseNeuron[ValueType]) InputCount() int {
	return len(neuron.weights)
}

func (neuron BaseNeuron[ValueType]) PropagateForward(
	inputs []ValueType,
) (outputValue ValueType, weightedSum ValueType) {
	actualInputCount, expectedInputCount := len(inputs), neuron.InputCount()
	if actualInputCount != expectedInputCount {
		panic(fmt.Sprintf(
			"unexpected input count: %d (expected: %d)",
			actualInputCount,
			expectedInputCount,
		))
	}

	weightedSum = neuron.bias
	for index, weight := range neuron.weights {
		weightedSum += inputs[index] * weight
	}

	return neuron.activationFunc.Apply(weightedSum), weightedSum
}
