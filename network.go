package perceptron

import (
	"errors"
	"fmt"
	"slices"

	"github.com/samber/mo"
)

type Network[ValueType ValueConstraint] interface {
	PropagateForward(inputs []ValueType) (outputValues []ValueType, weightedSums []ValueType)
}

type NetworkFactoryParams[ValueType ValueConstraint] struct {
	LayerDescriptions []LayerDescription[ValueType]
	LayerFactory      LayerFactory[ValueType]
	NeuronFactory     NeuronFactory[ValueType]
}

type NetworkFactory[ValueType ValueConstraint] func(
	params NetworkFactoryParams[ValueType],
) (Network[ValueType], error)

var _ Network[DefaultValueType] = BaseNetwork[DefaultValueType]{}

type BaseNetwork[ValueType ValueConstraint] struct {
	layers []Layer[ValueType]
}

func NewBaseNetwork[ValueType ValueConstraint](
	layers []Layer[ValueType],
) (BaseNetwork[ValueType], error) {
	if len(layers) == 0 {
		return BaseNetwork[ValueType]{}, errors.New("layers are required")
	}

	var previousLayerOption mo.Option[Layer[ValueType]]
	for index, layer := range layers {
		previousLayer, isPresent := previousLayerOption.Get()
		if !isPresent {
			previousLayerOption = mo.Some(layer)
			continue
		}

		if layer.InputCount() != previousLayer.OutputCount() {
			return BaseNetwork[ValueType]{}, fmt.Errorf(
				"unexpected input count in the layer #%d: %d (expected: %d)",
				index,
				layer.InputCount(),
				previousLayer.OutputCount(),
			)
		}

		previousLayerOption = mo.Some(layer)
	}

	return BaseNetwork[ValueType]{
		layers: slices.Clone(layers),
	}, nil
}

var _ NetworkFactory[DefaultValueType] = func(
	params NetworkFactoryParams[DefaultValueType],
) (Network[DefaultValueType], error) {
	return InitBaseNetwork(params)
}

func InitBaseNetwork[ValueType ValueConstraint](
	params NetworkFactoryParams[ValueType],
) (BaseNetwork[ValueType], error) {
	layers := make([]Layer[ValueType], 0, len(params.LayerDescriptions))
	for index, layerDescription := range params.LayerDescriptions {
		layer, err := params.LayerFactory(LayerFactoryParams[ValueType]{
			LayerDescription: layerDescription,
			NeuronFactory:    params.NeuronFactory,
		})
		if err != nil {
			return BaseNetwork[ValueType]{}, fmt.Errorf(
				"unable to create a new layer from the layer description #%d: %w",
				index,
				err,
			)
		}

		layers = append(layers, layer)
	}

	return NewBaseNetwork(layers)
}

func (network BaseNetwork[ValueType]) PropagateForward(
	inputs []ValueType,
) (outputValues []ValueType, weightedSums []ValueType) {
	for _, layer := range network.layers {
		outputValues, weightedSums = layer.PropagateForward(inputs)
		inputs = outputValues
	}

	return outputValues, weightedSums
}
