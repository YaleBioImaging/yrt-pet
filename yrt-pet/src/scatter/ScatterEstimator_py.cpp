/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/scatter/ScatterEstimator.hpp"

#include "yrt-pet/datastruct/image/Image.hpp"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_scatterestimator(py::module& m)
{
	auto c = py::class_<scatter::ScatterEstimator>(m, "ScatterEstimator");
	c.def(py::init<const Scanner&, const Image&, const Image&,
	               const ProjectionData&, size_t, size_t, size_t,
	               const Histogram3D*, const Histogram3D*, timestamp_t, int,
	               size_t, float, float, float, float, const std::string&, bool,
	               bool, float>(),
	      "scanner"_a, "lambda"_a, "mu"_a, "prompts"_a, "num_tof_bins"_a,
	      "num_planes"_a, "num_angles"_a, "randoms_his"_a = nullptr,
	      "sensitivity_his"_a = nullptr, "scan_duration"_a = 0,
	      "seedi"_a = scatter::SingleScatterSimulator::DefaultSeed,
	      "scatter_tails_mask_width"_a =
	          scatter::ScatterEstimator::DefaultScatterTailsMaskWidth,
	      "att_threshold_tail"_a =
	          scatter::ScatterEstimator::DefaultAttThresholdTail,
	      "att_threshold_sampling"_a =
	          scatter::SingleScatterSimulator::DefaultAttThresholdSampling,
	      "num_samp_frac"_a =
	          scatter::SingleScatterSimulator::DefaultNumSampFrac,
	      "detection_threshold"_a =
	          scatter::SingleScatterSimulator::DefaultDetectionThreshold,
	      "saveIntermediary_dir"_a = "", "only_direct_planes"_a = true,
	      "use_gpu"_a = false,
	      "lor_downsampling"_a =
	          scatter::ScatterEstimator::DefaultLORDownsamplingFactor);

	// Allocation
	c.def("allocate", &scatter::ScatterEstimator::allocate);

	// Main function
	c.def("computeTailFittedScatterEstimate",
	      &scatter::ScatterEstimator::computeTailFittedScatterEstimate,
	      "unscaled_scatter_estimate"_a = nullptr,
	      "Compute the scatter estimate and perform the tail fitting. To skip "
	      "the scatter estimation calculation and only perform the "
	      "tail-fitting, provide an unscaled scatter estimate as a parameter.");

	// Steps
	c.def("computeScatterEstimate",
	      &scatter::ScatterEstimator::computeScatterEstimate);
	c.def(
	    "computeAttenuationInsideMaskInScatterSpace",
	    &scatter::ScatterEstimator::computeAttenuationInsideMaskInScatterSpace);
	c.def_static("computeInsideMaskInScatterSpace",
	             &scatter::ScatterEstimator::computeInsideMaskInScatterSpace,
	             "image"_a, "threshold"_a, "inside_mask"_a);
	c.def("computeScatterTailsMask",
	      &scatter::ScatterEstimator::computeScatterTailsMask);
	c.def_static("computeTailsMask",
	             &scatter::ScatterEstimator::computeTailsMask, "inside_mask"_a,
	             "tails_mask"_a,
	             "mask_width"_a =
	                 scatter::ScatterEstimator::DefaultScatterTailsMaskWidth);
	c.def("computePromptsAndRandomsInScatterSpace",
	      &scatter::ScatterEstimator::computePromptsInScatterSpace);
	c.def(
	    "computeSensitivityAndRandomsInScatterSpace",
	    &scatter::ScatterEstimator::computeSensitivityAndRandomsInScatterSpace);
	c.def("computeTailFittingFactor",
	      &scatter::ScatterEstimator::computeTailFittingFactor);

	// Getters
	c.def("getScatterEstimate", &scatter::ScatterEstimator::getScatterEstimate);
	c.def("getPromptsInScatterSpace",
	      &scatter::ScatterEstimator::getPromptsInScatterSpace);
	c.def("getRandomsInScatterSpace",
	      &scatter::ScatterEstimator::getRandomsInScatterSpace);
	c.def("getInsideMaskInScatterSpace",
	      &scatter::ScatterEstimator::getInsideMaskInScatterSpace);
	c.def("getTailInScatterSpace",
	      &scatter::ScatterEstimator::getTailInScatterSpace);
	c.def("useRandomsEstimates",
	      &scatter::ScatterEstimator::useRandomsEstimates);
	c.def("useSensitivity", &scatter::ScatterEstimator::useSensitivity);
}
}  // namespace yrt
