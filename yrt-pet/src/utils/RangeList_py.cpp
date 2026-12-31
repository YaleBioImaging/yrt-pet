/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/utils/RangeList.hpp"

#include <sstream>
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace py::literals;

namespace yrt
{
void py_setup_utilities_rangelist(py::module& m)
{
	auto c_range = py::class_<util::RangeList>(m, "RangeList");
	c_range.def(py::init<>());
	c_range.def(py::init<const std::string&>());
	c_range.def("isIn", &util::RangeList::isIn, py::arg("idx"));
	c_range.def("contains", &util::RangeList::contains, py::arg("idx"));
	c_range.def("empty", &util::RangeList::empty);
	c_range.def_static("makeRangeListStep", &util::RangeList::makeRangeListStep,
	                   py::arg("begin"), py::arg("end_incl"), py::arg("step"));
	c_range.def(
	    "insertSorted", [](util::RangeList& self, int begin, int end)
	    { self.insertSorted(begin, end); }, py::arg("begin"), py::arg("end"));
	c_range.def("__repr__",
	            [](const util::RangeList& self)
	            {
		            std::stringstream ss;
		            ss << self;
		            return ss.str();
	            });
	c_range.def("__getitem__",
	            [](const util::RangeList& self, const int idx)
	            {
		            const std::pair<int, int>& range = self.get().at(idx);
		            return py::make_tuple(range.first, range.second);
	            });
}
}  // namespace yrt
