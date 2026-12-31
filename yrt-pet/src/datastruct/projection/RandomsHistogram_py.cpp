/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/projection/RandomsHistogram.hpp"
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_randomshistogram(py::module& m)
{
	auto c = py::class_<RandomsHistogram, Histogram>(m, "RandomsHistogram");
	c.def(py::init<const Scanner&, float>(), "scanner"_a, "tau"_a = 0.f);
	c.def(py::init<const Scanner&, const std::string&>(), "scanner"_a,
	      "filename"_a);
	c.def("populateFromListMode", &RandomsHistogram::populateFromListMode,
	      "list_mode"_a);
	c.def("setSinglesRates", &RandomsHistogram::setSinglesRates, "singles"_a);
	c.def("estimateRandoms", &RandomsHistogram::estimateRandoms, "d1"_a,
	      "d2"_a);
	c.def("setTimeWindow", &RandomsHistogram::setTimeWindow, "time_window"_a,
	      "Change the time window (in seconds) used for estimating randoms");
	c.def("getTimeWindow", &RandomsHistogram::getTimeWindow,
	      "Get the time window (in seconds) used for estimating randoms");
	c.def("getSinglesRates", &RandomsHistogram::getSinglesRates, "det_id"_a,
	      "Get the singles rates of a given detector");
	c.def("writeToFile", &RandomsHistogram::writeToFile, "filename"_a);
	c.def("readFromFile", &RandomsHistogram::readFromFile, "filename"_a);
}
}  // namespace yrt
