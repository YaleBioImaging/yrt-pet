/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/projection/ProjectionData.hpp"
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_projectiondata(py::module& m)
{
	auto c = py::class_<ProjectionData, Variable>(m, "ProjectionData");
	c.def("getScanner", &ProjectionData::getScanner);
	c.def("count", &ProjectionData::count);
	c.def("getProjectionValue", &ProjectionData::getProjectionValue, "bin"_a);
	c.def("setProjectionValue", &ProjectionData::setProjectionValue, "bin"_a,
	      "value"_a);
	c.def("getDetector1", &ProjectionData::getDetector1, "bin"_a);
	c.def("getDetector2", &ProjectionData::getDetector2, "bin"_a);
	c.def(
	    "getDetectorPair",
	    [](const ProjectionData& self, bin_t ev)
	    {
		    auto [d1, d2] = self.getDetectorPair(ev);
		    return py::make_tuple(d1, d2);
	    },
	    "bin"_a);
	c.def("getHistogramBin", &ProjectionData::getHistogramBin, "bin"_a);
	c.def("getBinIter", &ProjectionData::getBinIter, "num_subsets"_a,
	      "idx_subset"_a);
	c.def(
	    "getBinIter", [](const ProjectionData& self)
	    { return self.getBinIter(1, 0); }, "Alias for \"getBinIter(1,0)\"");
	c.def("getTimestamp", &ProjectionData::getTimestamp, "bin"_a);
	c.def("getMotionFrame", &ProjectionData::getMotionFrame, "bin"_a);
	c.def("getDynamicFrame", &ProjectionData::getDynamicFrame, "bin"_a);
	c.def("isUniform", &ProjectionData::isUniform);
	c.def("getRandomsEstimate", &ProjectionData::getRandomsEstimate, "bin"_a);
	c.def("hasTOF", &ProjectionData::hasTOF);
	c.def("hasRandomsEstimates", &ProjectionData::hasRandomsEstimates);
	c.def("getTOFValue", &ProjectionData::getTOFValue, "bin"_a);
	c.def("hasMotion", &ProjectionData::hasMotion);
	c.def("hasDynamicFraming", &ProjectionData::hasDynamicFraming);
	c.def("getNumMotionFrames", &ProjectionData::getNumMotionFrames);
	c.def("getNumDynamicFrames", &ProjectionData::getNumDynamicFrames);
	c.def("getTransformOfMotionFrame",
	      &ProjectionData::getTransformOfMotionFrame, "frame"_a);
	c.def("getDurationOfMotionFrame", &ProjectionData::getDurationOfMotionFrame,
	      "frame"_a);
	c.def("getScanDuration", &ProjectionData::getScanDuration,
	      "Return the duration of the scan in milliseconds");
	c.def("hasArbitraryLORs", &ProjectionData::hasArbitraryLORs);
	c.def(
	    "getArbitraryLOR",
	    [](const ProjectionData& self, bin_t bin)
	    {
		    const Line3D l = self.getArbitraryLOR(bin);
		    // Return the raw data
		    return py::make_tuple(l.point1.x, l.point1.y, l.point1.z,
		                          l.point2.x, l.point2.y, l.point2.z);
	    },
	    "bin"_a);
	c.def(
	    "getLOR", [](const ProjectionData& self, bin_t bin)
	    { return self.getLOR(bin, nullptr); }, "bin"_a);
	c.def("getLOR", &ProjectionData::getLOR, "bin"_a, "det_pair"_a);
	c.def("clearProjections", &ProjectionData::clearProjections, "value"_a);
	c.def("divideMeasurements", &ProjectionData::divideMeasurements,
	      "measurements"_a, "bin_iter"_a);
}
}  // namespace yrt
