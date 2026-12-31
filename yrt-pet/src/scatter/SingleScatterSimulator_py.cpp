/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/scatter/SingleScatterSimulator.hpp"

#include "yrt-pet/datastruct/image/Image.hpp"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_singlescattersimulator(py::module& m)
{
	auto c = py::class_<scatter::SingleScatterSimulator>(
	    m, "SingleScatterSimulator");
	c.def(py::init<const Scanner&, const Image&, const Image&, int, float,
	               float, float>(),
	      "scanner"_a, "attenuation_image"_a, "source_image"_a, "seed"_a,
	      "att_threshold_sampling"_a =
	          scatter::SingleScatterSimulator::DefaultAttThresholdSampling,
	      "num_samp_frac"_a =
	          scatter::SingleScatterSimulator::DefaultNumSampFrac,
	      "detection_threshold"_a =
	          scatter::SingleScatterSimulator::DefaultDetectionThreshold);
	c.def("runSSS", &scatter::SingleScatterSimulator::runSSS,
	      "out_scatter_space"_a, "only_direct_planes"_a = false);
#if BUILD_CUDA
	c.def(
	    "runSSSDevice",
	    [](const scatter::SingleScatterSimulator& self, ScatterSpace& outScs,
	       bool onlyDirectPlanes)
	    { self.runSSSDevice(outScs, onlyDirectPlanes); },
	    "out_scatter_space"_a, "only_direct_planes"_a = false);
#endif
	c.def("computeSingleScatterInLOR",
	      &scatter::SingleScatterSimulator::computeSingleScatterInLOR, "lor"_a,
	      "tof"_a);
	c.def("getSamplePoint", &scatter::SingleScatterSimulator::getSamplePoint,
	      "i"_a);
	c.def("getNumSamples", &scatter::SingleScatterSimulator::getNumSamples);
}
}  // namespace yrt
