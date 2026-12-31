/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/scatter/ScatterSpace.hpp"

#include <pybind11/numpy.h>
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace py::literals;

namespace yrt
{
void py_setup_scatterspace(py::module& m)
{
	// ScatterSpaceIndex struct
	auto c_idx =
	    py::class_<ScatterSpace::ScatterSpaceIndex>(m, "ScatterSpaceIndex");
	c_idx.def(py::init<>());
	c_idx.def(py::init<size_t, size_t, size_t, size_t, size_t>(),
	          "tof_bin_idx"_a, "plane_idx1"_a, "angle_idx1"_a, "plane_idx2"_a,
	          "angle_idx2"_a);
	c_idx.def_readwrite("tofBin", &ScatterSpace::ScatterSpaceIndex::tofBin);
	c_idx.def_readwrite("planeIndex1",
	                    &ScatterSpace::ScatterSpaceIndex::planeIndex1);
	c_idx.def_readwrite("angleIndex1",
	                    &ScatterSpace::ScatterSpaceIndex::angleIndex1);
	c_idx.def_readwrite("planeIndex2",
	                    &ScatterSpace::ScatterSpaceIndex::planeIndex2);
	c_idx.def_readwrite("angleIndex2",
	                    &ScatterSpace::ScatterSpaceIndex::angleIndex2);
	c_idx.def("__repr__",
	          [](const ScatterSpace::ScatterSpaceIndex& self)
	          {
		          std::stringstream ss;
		          ss << "tof_bin_idx=\t" << self.tofBin << "\n";
		          ss << "plane_idx1=\t" << self.planeIndex1 << "\n";
		          ss << "angle_idx1=\t" << self.angleIndex1 << "\n";
		          ss << "plane_idx2=\t" << self.planeIndex2 << "\n";
		          ss << "angle_idx2=\t" << self.angleIndex2 << "\n";
		          return ss.str();
	          });

	// ScatterSpacePosition struct
	auto c_pos = py::class_<ScatterSpace::ScatterSpacePosition>(
	    m, "ScatterSpacePosition");
	c_pos.def(py::init<>());
	c_pos.def(py::init<float, float, float, float, float>(), "tof_ps"_a,
	          "plane_pos1"_a, "angle1"_a, "plane_pos2"_a, "angle2"_a);
	c_pos.def_readwrite("tof_ps", &ScatterSpace::ScatterSpacePosition::tof_ps);
	c_pos.def_readwrite("planePosition1",
	                    &ScatterSpace::ScatterSpacePosition::planePosition1);
	c_pos.def_readwrite("angle1", &ScatterSpace::ScatterSpacePosition::angle1);
	c_pos.def_readwrite("planePosition2",
	                    &ScatterSpace::ScatterSpacePosition::planePosition2);
	c_pos.def_readwrite("angle2", &ScatterSpace::ScatterSpacePosition::angle2);
	c_pos.def("__repr__",
	          [](const ScatterSpace::ScatterSpacePosition& self)
	          {
		          std::stringstream ss;
		          ss << "tof_ps=\t" << self.tof_ps << " ps\n";
		          ss << "plane_pos1=\t" << self.planePosition1 << " mm\n";
		          ss << "angle1=\t" << self.angle1 << " rad\n";
		          ss << "plane_pos2=\t" << self.planePosition2 << " mm\n";
		          ss << "angle2=\t" << self.angle2 << " rad\n";
		          return ss.str();
	          });

	// ScatterSpace class
	auto c = py::class_<ScatterSpace, Histogram>(m, "ScatterSpace",
	                                             py::buffer_protocol());
	c.def(py::init<const Scanner&, const std::string&>(), "scanner"_a,
	      "fname"_a);
	c.def(py::init<const Scanner&, size_t, size_t, size_t>(), "scanner"_a,
	      "num_tof_bins"_a, "num_planes"_a, "num_angles"_a);
	c.def("allocate", &ScatterSpace::allocate);
	c.def("isMemoryValid", &ScatterSpace::isMemoryValid);

	// I/O
	c.def("readFromFile", &ScatterSpace::readFromFile, "filename"_a);
	c.def("writeToFile", &ScatterSpace::writeToFile, "filename"_a);

	// Access methods
	c.def("getNearestNeighborIndex", &ScatterSpace::getNearestNeighborIndex,
	      "pos"_a);
	c.def("getNearestNeighborValue", &ScatterSpace::getNearestNeighborValue,
	      "pos"_a);
	c.def("getLinearInterpolationValue",
	      &ScatterSpace::getLinearInterpolationValue, "pos"_a);

	// Helpers
	c.def_static(
	    "computeCylindricalCoordinates",
	    [](const Line3D& lor)
	    {
		    // Compute cylindrical coordinates from two points
		    float planePos1, angle1, planePos2, angle2;
		    ScatterSpace::computeCylindricalCoordinates(lor, planePos1, angle1,
		                                                planePos2, angle2);

		    // Return as tuple
		    return py::make_tuple(planePos1, angle1, planePos2, angle2);
	    },
	    "lor"_a, "Compute cylindrical coordinates from an LOR");
	c.def("getVirtualDetectorPos", &ScatterSpace::getVirtualDetectorPos,
	      "plane_idx"_a, "angle_idx"_a,
	      "Get the coordinates of a detector in the virtual scanner used by "
	      "the scatter space using the corresponding plane and angle index");
	c.def("cylindricalCoordinatesToPoint",
	      &ScatterSpace::cylindricalCoordinatesToPoint, "plane_pos"_a,
	      "angle_pos"_a,
	      "Get the cartesian coordinates from the given cylindrical "
	      "coordinates (uses the member scanner radius)");
	c.def("lineFromCylindricalCoordinates",
	      &ScatterSpace::lineFromCylindricalCoordinates, "plane_pos1"_a,
	      "angle1"_a, "plane_pos2"_a, "angle2"_a,
	      "Gather an LOR from a pair of cylindrical coordinates (Using the "
	      "scanner radius)");

	// Getters
	c.def("getPosition", &ScatterSpace::getPosition, "idx"_a);
	c.def("getTOFAndLORFromIndex", &ScatterSpace::getTOFAndLORFromIndex,
	      "idx"_a);
	c.def("getLORFromIndex", &ScatterSpace::getLORFromIndex, "idx"_a);
	c.def("histogramBinToScatterSpacePosition",
	      &ScatterSpace::histogramBinToScatterSpacePosition, "histo_bin_id"_a);

	// Index <-> Position conversions
	c.def("getTOF_ps", &ScatterSpace::getTOF_ps, "tof_bin_idx"_a);
	c.def("getPlanePosition", &ScatterSpace::getPlanePosition, "plane_idx"_a);
	c.def("getAngle", &ScatterSpace::getAngle, "angle_idx"_a);
	c.def("getTOFBin", &ScatterSpace::getTOFBin, "tof_ps"_a);
	c.def("getPlaneIndex", &ScatterSpace::getPlaneIndex, "plane_pos"_a);
	c.def("getAngleIndex", &ScatterSpace::getAngleIndex, "angle"_a);

	// Get/Set values
	c.def("getValue",
	      static_cast<float (ScatterSpace::*)(
	          const ScatterSpace::ScatterSpaceIndex& idx) const>(
	          &ScatterSpace::getValue),
	      "idx"_a);
	c.def("getValue",
	      static_cast<float (ScatterSpace::*)(
	          size_t tofBin, size_t planeIndex1, size_t angleIndex1,
	          size_t planeIndex2, size_t angleIndex2) const>(
	          &ScatterSpace::getValue),
	      "tof_bin_idx"_a, "plane_idx1"_a, "angle_idx1"_a, "plane_idx2"_a,
	      "angle_idx2"_a);
	c.def("getValueFlat", &ScatterSpace::getValueFlat, "flat_idx"_a);
	c.def("setValue",
	      py::overload_cast<const ScatterSpace::ScatterSpaceIndex&, float>(
	          &ScatterSpace::setValue),
	      "idx"_a, "value"_a);
	c.def("setValue",
	      py::overload_cast<size_t, size_t, size_t, size_t, size_t, float>(
	          &ScatterSpace::setValue),
	      "tof_bin_idx"_a, "plane_idx1"_a, "angle_idx1"_a, "plane_idx2"_a,
	      "angle_idx2"_a, "value"_a);
	c.def("setValueFlat", &ScatterSpace::setValueFlat, "flat_idx"_a, "value"_a);
	c.def("incrementValue",
	      static_cast<void (ScatterSpace::*)(
	          const ScatterSpace::ScatterSpaceIndex& idx, float value)>(
	          &ScatterSpace::incrementValue),
	      "idx"_a, "value"_a);
	c.def("incrementValue",
	      static_cast<void (ScatterSpace::*)(
	          size_t tofBin, size_t planeIndex1, size_t angleIndex1,
	          size_t planeIndex2, size_t angleIndex2, float value)>(
	          &ScatterSpace::incrementValue),
	      "tof_bin_idx"_a, "plane_idx1"_a, "angle_idx1"_a, "plane_idx2"_a,
	      "angle_idx2"_a, "value"_a);
	c.def("incrementValueFlat", &ScatterSpace::incrementValueFlat, "flat_idx"_a,
	      "value"_a);
	c.def("scaleValues", &ScatterSpace::scaleValues, "scale"_a);
	c.def("fill", &ScatterSpace::fill, "value"_a);

	// Utility functions
	c.def("symmetrizeIfNeeded", &ScatterSpace::symmetrizeIfNeeded);
	c.def("fillNonDirectPlanes", &ScatterSpace::fillNonDirectPlanes,
	      "Populate the non-direct planes using the direct plane in between");
	c.def("clampTOF", &ScatterSpace::clampTOF, "tof_ps"_a);
	c.def("clampPlanePosition", &ScatterSpace::clampPlanePosition,
	      "plane_pos"_a);
	c.def_static("wrapAngle", &ScatterSpace::wrapAngle, "angle"_a);
	c.def("wrapAngleIndex", &ScatterSpace::wrapAngleIndex, "angle_idx"_a);

	// Size information
	c.def("getNumTOFBins", &ScatterSpace::getNumTOFBins);
	c.def("getNumPlanes", &ScatterSpace::getNumPlanes);
	c.def("getNumAngles", &ScatterSpace::getNumAngles);
	c.def("getSizeTotal", &ScatterSpace::getSizeTotal);
	c.def("unravelIndex", &ScatterSpace::unravelIndex, "flat_idx"_a);
	c.def("getFlatIdx", &ScatterSpace::getFlatIdx, "idx"_a);

	// Step sizes
	c.def("getTOFBinStep_ps", &ScatterSpace::getTOFBinStep_ps);
	c.def("getPlaneStep", &ScatterSpace::getPlaneStep);
	c.def("getAngleStep", &ScatterSpace::getAngleStep);

	c.def("getMinSampledPlanePosition",
	      &ScatterSpace::getMinSampledPlanePosition);
	c.def("getMaxSampledPlanePosition",
	      &ScatterSpace::getMaxSampledPlanePosition);
	c.def("getMinSampledAngle", &ScatterSpace::getMinSampledAngle);
	c.def("getMaxSampledAngle", &ScatterSpace::getMaxSampledAngle);

	// Scanner properties
	c.def("getAxialFOV", &ScatterSpace::getAxialFOV);
	c.def("getRadius", &ScatterSpace::getRadius);
	c.def("getDiameter", &ScatterSpace::getDiameter);
	c.def("getMaxTOF_ps", &ScatterSpace::getMaxTOF_ps);

	c.def_buffer(
	    [](ScatterSpace& self) -> py::buffer_info
	    {
		    auto& d = self.getData();
		    return py::buffer_info(d.getRawPointer(), sizeof(float),
		                           py::format_descriptor<float>::format(), 5,
		                           d.getDims(), d.getStrides());
	    });
}
}  // namespace yrt
