/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/scanner/Scanner.hpp"

#include <pybind11/numpy.h>
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <utility>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_scanner(pybind11::module& m)
{
	auto c = py::class_<Scanner>(m, "Scanner");
	c.def_property_readonly_static("SCANNER_FILE_VERSION", [](py::object)
	                               { return Scanner::SCANNER_FILE_VERSION; });

	c.def(py::init<std::string, float, float, float, float, float, size_t,
	               size_t, size_t, size_t, size_t, size_t>(),
	      "scanner_name"_a, "axial_fov"_a, "crystal_size_z"_a,
	      "crystal_size_trans"_a, "crystal_depth"_a, "scanner_radius"_a,
	      "dets_per_ring"_a, "num_rings"_a, "num_doi"_a, "max_ring_diff"_a,
	      "min_ang_diff"_a, "dets_per_block"_a,
	      "Create a scanner while using the parameters to generate a regular "
	      "structure. The structure can still later be overridden by a LUT");
	c.def(py::init<const std::string&>(), "fname"_a,
	      "Create a scanner using a given JSON file");
	c.def("getNumDets", &Scanner::getNumDets);
	c.def("getExpectedNumDets", &Scanner::getExpectedNumDets);
	c.def("getDetectorPos", &Scanner::getDetectorPos, "det_id"_a);
	c.def("getDetectorOrient", &Scanner::getDetectorOrient, "det_id"_a);
	c.def("isDetectorAllowed", &Scanner::isDetectorAllowed, "det_id"_a);
	c.def("isValid", &Scanner::isValid);
	c.def("hasMask", &Scanner::hasMask);
	c.def("addMask", static_cast<void (Scanner::*)(const DetectorMask&)>(
	                     &Scanner::addMask));
	c.def("addMask", static_cast<void (Scanner::*)(const std::string&)>(
	                     &Scanner::addMask));
	c.def_readwrite("scannerName", &Scanner::scannerName);
	c.def_readwrite("axialFOV", &Scanner::axialFOV);
	c.def_readwrite("crystalSize_z", &Scanner::crystalSize_z);
	c.def_readwrite("crystalSize_trans", &Scanner::crystalSize_trans);
	c.def_readwrite("crystalDepth", &Scanner::crystalDepth);
	c.def_readwrite("scannerRadius", &Scanner::scannerRadius);
	c.def_readwrite("energyResolution", &Scanner::energyResolution);
	c.def_readwrite("energyLLD", &Scanner::energyLLD);
	c.def_readwrite("detsPerRing", &Scanner::detsPerRing);
	c.def_readwrite("numRings", &Scanner::numRings);
	c.def_readwrite("numDOI", &Scanner::numDOI);
	c.def_readwrite("maxRingDiff", &Scanner::maxRingDiff);
	c.def_readwrite("minAngDiff", &Scanner::minAngDiff);
	c.def_readwrite("detsPerBlock", &Scanner::detsPerBlock);
	c.def(
	    "createLUT",
	    [](const Scanner& self)
	    {
		    ASSERT_MSG(self.getNumDets() > 0, "The scanner LUT is empty");
		    const auto lut = std::make_unique<Array2DOwned<float>>();
		    self.createLUT(*lut.get());
		    const size_t shape[2]{self.getNumDets(), 6};
		    auto lut_array = py::array_t<float>(
		        shape, std::move(lut.get())->getRawPointer());
		    return lut_array;
	    },
	    "Package the scanner LUT in a numpy array");
	c.def("readFromFile", &Scanner::readFromFile, "fname"_a);
	c.def("readFromString", &Scanner::readFromString, "json_string"_a);
	c.def(pybind11::pickle([](const Scanner& s) { return s.getScannerPath(); },
	                       [](const std::string& fname)
	                       {
		                       std::unique_ptr<Scanner> s =
		                           std::make_unique<Scanner>(fname);
		                       return s;
	                       }));
	c.def("setDetectorSetup",
	      [](Scanner& s, const std::shared_ptr<DetectorSetup>& detCoords)
	      { s.setDetectorSetup(detCoords); });
	c.def("getDetectorSetup", &Scanner::getDetectorSetup);
}
}  // namespace yrt
