/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/projection/SparseHistogram.hpp"
#include <pybind11/numpy.h>
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_sparsehistogram(py::module& m)
{
	auto c = py::class_<SparseHistogram, Histogram>(m, "SparseHistogram");
	c.def(py::init<const Scanner&>(), "scanner"_a);
	c.def(py::init<const Scanner&, const std::string&>(), "scanner"_a,
	      "filename"_a);
	c.def(py::init<const Scanner&, const ProjectionData&>(), "scanner"_a,
	      "projection_data"_a);
	c.def("allocate", &SparseHistogram::allocate, "num_bins"_a);
	c.def(
	    "accumulate",
	    static_cast<void (SparseHistogram::*)(
	        det_pair_t detPair, float projValue)>(&SparseHistogram::accumulate),
	    "det_pair"_a, "proj_value"_a);
	c.def(
	    "accumulate",
	    [](SparseHistogram& self, const ProjectionData& projData,
	       bool ignoreZeros, bool printProgress)
	    {
		    if (ignoreZeros)
		    {
			    if (printProgress)
			    {
				    self.accumulate<true, true>(projData);
			    }
			    else
			    {
				    self.accumulate<true, false>(projData);
			    }
		    }
		    else
		    {
			    if (printProgress)
			    {
				    self.accumulate<false, true>(projData);
			    }
			    else
			    {
				    self.accumulate<false, false>(projData);
			    }
		    }
	    },
	    "proj_data"_a, "ignore_zeros"_a = true, "print_progress"_a = true);
	c.def("getProjectionValueFromDetPair",
	      &SparseHistogram::getProjectionValueFromDetPair, "det_pair"_a);
	c.def("readFromFile", &SparseHistogram::readFromFile, "filename"_a);
	c.def("writeToFile", &SparseHistogram::writeToFile, "filename"_a);
}
}  // namespace yrt
