package perceptron

import (
	"errors"
	"fmt"
	"slices"

	"github.com/samber/mo"
)

type Layer[ValueType ValueConstraint] interface {
	InputCount() int
	OutputCount() int
	PropagateForward(inputs []ValueType) (outputValues []ValueType, weightedSums []ValueType)
}

type LayerDescription[ValueType ValueConstraint] struct {
	InputCount        int
	NeuronCount       int
	ActivationFunc    ActivationFunc[ValueType]
	WeightInitializer WeightInitializer[ValueType]
}

type LayerFactoryParams[ValueType ValueConstraint] struct {
	LayerDescription LayerDescription[ValueType]
	NeuronFactory    NeuronFactory[ValueType]
}

type LayerFactory[ValueType ValueConstraint] func(
	params LayerFactoryParams[ValueType],
) (Layer[ValueType], error)

var _ Layer[DefaultValueType] = BaseLayer[DefaultValueType]{}

type BaseLayer[ValueType ValueConstraint] struct {
	neurons []Neuron[ValueType]
}

func NewBaseLayer[ValueType ValueConstraint](
	neurons []Neuron[ValueType],
) (BaseLayer[ValueType], error) {
	if len(neurons) == 0 {
		return BaseLayer[ValueType]{}, errors.New("neurons are required")
	}

	var layerInputCountOption mo.Option[int]
	for index, neuron := range neurons {
		layerInputCount, isPresent := layerInputCountOption.Get()
		if !isPresent {
			layerInputCountOption = mo.Some(neuron.InputCount())
			continue
		}

		if neuron.InputCount() != layerInputCount {
			return BaseLayer[ValueType]{}, fmt.Errorf(
				"unexpected input count in the neuron #%d: %d (expected: %d)",
				index,
				neuron.InputCount(),
				layerInputCount,
			)
		}
	}

	return BaseLayer[ValueType]{
		neurons: slices.Clone(neurons),
	}, nil
}

var _ LayerFactory[DefaultValueType] = func(
	params LayerFactoryParams[DefaultValueType],
) (Layer[DefaultValueType], error) {
	return InitBaseLayer(params)
}

func InitBaseLayer[ValueType ValueConstraint](
	params LayerFactoryParams[ValueType],
) (BaseLayer[ValueType], error) {
	neurons := make([]Neuron[ValueType], 0, params.LayerDescription.NeuronCount)
	for index := range params.LayerDescription.NeuronCount {
		neuron, err := params.NeuronFactory(NeuronFactoryParams[ValueType]{
			InputCount:        params.LayerDescription.InputCount,
			ActivationFunc:    params.LayerDescription.ActivationFunc,
			WeightInitializer: params.LayerDescription.WeightInitializer,
			InitWeightParams: InitWeightParams{
				InputCount:  params.LayerDescription.InputCount,
				OutputCount: params.LayerDescription.NeuronCount,
			},
		})
		if err != nil {
			return BaseLayer[ValueType]{}, fmt.Errorf(
				"unable to create a new neuron with the index #%d: %w",
				index,
				err,
			)
		}

		neurons = append(neurons, neuron)
	}

	return NewBaseLayer(neurons)
}

func (layer BaseLayer[ValueType]) InputCount() int {
	return layer.neurons[0].InputCount()
}

func (layer BaseLayer[ValueType]) OutputCount() int {
	return len(layer.neurons)
}

func (layer BaseLayer[ValueType]) PropagateForward(
	inputs []ValueType,
) (outputValues []ValueType, weightedSums []ValueType) {
	if len(inputs) != layer.InputCount() {
		panic(fmt.Sprintf(
			"unexpected input count: %d (expected: %d)",
			len(inputs),
			layer.InputCount(),
		))
	}

	outputValues, weightedSums =
		make([]ValueType, 0, layer.OutputCount()), make([]ValueType, 0, layer.OutputCount())
	for _, neuron := range layer.neurons {
		outputValue, weightedSum := neuron.PropagateForward(inputs)
		outputValues, weightedSums = append(outputValues, outputValue), append(weightedSums, weightedSum)
	}

	return outputValues, weightedSums
}
