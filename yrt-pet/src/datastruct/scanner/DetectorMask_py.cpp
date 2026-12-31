/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/scanner/DetectorMask.hpp"

#include "yrt-pet/datastruct/scanner/Scanner.hpp"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_detectormask(pybind11::module& m)
{
	auto c = py::class_<DetectorMask>(m, "DetectorMask", py::buffer_protocol());
	c.def(py::init<size_t>(), "num_dets"_a);
	c.def(py::init<const std::string&>(), "fname"_a);
	c.def(py::init<const Array1DBase<bool>&>(), "mask_array"_a);
	c.def(py::init<const Array3DBase<float>&>(), "mask_array"_a);
	c.def(py::init<const DetectorMask&>(), "other"_a);
	c.def("setNumDets", &DetectorMask::setNumDets);
	c.def("readFromFile", &DetectorMask::readFromFile, "fname"_a);
	c.def_buffer(
	    [](DetectorMask& self) -> py::buffer_info
	    {
		    Array1DOwned<bool>& d = self.getData();
		    return py::buffer_info(d.getRawPointer(), sizeof(bool),
		                           py::format_descriptor<bool>::format(), 1,
		                           d.getDims(), d.getStrides());
	    });
	c.def("getData",
	      static_cast<const Array1DOwned<bool>& (DetectorMask::*)() const>(
	          &DetectorMask::getData),
	      py::return_value_policy::reference_internal);
	c.def("enableAllDetectors", &DetectorMask::enableAllDetectors);
	c.def("disableAllDetectors", &DetectorMask::disableAllDetectors);
	c.def("setDetectorEnabled", &DetectorMask::setDetectorEnabled, "det_id"_a,
	      "enabled"_a);
	c.def("enableDetector", &DetectorMask::enableDetector, "det_id"_a);
	c.def("disableDetector", &DetectorMask::disableDetector, "det_id"_a);
	c.def("checkAgainstScanner", &DetectorMask::checkAgainstScanner);
	c.def("getNumDets", &DetectorMask::getNumDets);
	c.def("checkDetector", &DetectorMask::checkDetector, "det_id"_a);
	c.def("isDetectorEnabled", &DetectorMask::isDetectorEnabled, "det_id"_a);
	c.def("areAllDetectorsEnabled", &DetectorMask::areAllDetectorsEnabled);
	c.def("areAllDetectorsDisabled", &DetectorMask::areAllDetectorsDisabled);
	c.def("writeToFile", &DetectorMask::writeToFile, "fname"_a);
	c.def("logicalAndWithOther", &DetectorMask::logicalAndWithOther, "other"_a);
	c.def("logicalOrWithOther", &DetectorMask::logicalOrWithOther, "other"_a);
	c.def("logicalXorWithOther", &DetectorMask::logicalXorWithOther, "other"_a);
	c.def("logicalNandWithOther", &DetectorMask::logicalNandWithOther,
	      "other"_a);
	c.def("countEnabledDetectors", &DetectorMask::countEnabledDetectors);
	c.def("countDisabledDetectors", &DetectorMask::countDisabledDetectors);
}

}  // namespace yrt
