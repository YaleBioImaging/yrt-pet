/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/scanner/DetectorSetup.hpp"
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_detectorsetup(pybind11::module& m)
{
	auto c = py::class_<DetectorSetup, std::shared_ptr<DetectorSetup>>(
	    m, "DetectorSetup");
	c.def("getNumDets", &DetectorSetup::getNumDets);
	c.def("getXpos", &DetectorSetup::getXpos, "det_id"_a);
	c.def("getYpos", &DetectorSetup::getYpos, "det_id"_a);
	c.def("getZpos", &DetectorSetup::getZpos, "det_id"_a);
	c.def("getXorient", &DetectorSetup::getXorient, "det_id"_a);
	c.def("getYorient", &DetectorSetup::getYorient, "det_id"_a);
	c.def("getZorient", &DetectorSetup::getZorient, "det_id"_a);
	c.def("getPos", &DetectorSetup::getPos, "det_id"_a);
	c.def("getOrient", &DetectorSetup::getOrient, "det_id"_a);
	c.def("writeToFile", &DetectorSetup::writeToFile,"fname"_a);
	c.def("hasMask", &DetectorSetup::hasMask);
	c.def("addMask", static_cast<void(DetectorSetup::*)(const std::string&)>(&DetectorSetup::addMask), "mask_fname"_a);
	c.def("addMask", static_cast<void(DetectorSetup::*)(const DetectorMask& mask)>(&DetectorSetup::addMask), "mask"_a);
	c.def("getMask", &DetectorSetup::getMask);
}
}  // namespace yrt
