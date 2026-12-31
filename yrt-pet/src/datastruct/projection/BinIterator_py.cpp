/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/projection/BinIterator.hpp"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_biniterator(py::module& m)
{
	auto c = py::class_<BinIterator>(m, "BinIterator");
	c.def("get", &BinIterator::get, "idx"_a);
	c.def("begin", &BinIterator::begin);
	c.def("end", &BinIterator::end);
	c.def("size", &BinIterator::size);

	auto c_range =
	    py::class_<BinIteratorRange, BinIterator>(m, "BinIteratorRange");
	c_range.def(py::init<bin_t>(), "num"_a);
	c_range.def(py::init<bin_t, bin_t, bin_t>(), "idx_start"_a, "idx_end"_a,
	            "idx_stride"_a = 1);

	auto c_vector =
	    py::class_<BinIteratorVector, BinIterator>(m, "BinIteratorVector");
	c_vector.def(py::init(
	                 [](const std::vector<bin_t>& vec)
	                 {
		                 auto idxs = std::make_unique<std::vector<bin_t>>(vec);
		                 return BinIteratorVector(idxs);
	                 }),
	             "indices"_a);

	auto c_chronological =
	    py::class_<BinIteratorChronological, BinIteratorRange>(
	        m, "BinIteratorChronological");
	c_chronological.def(py::init<bin_t, bin_t, bin_t>(), "num_subsets"_a,
	                    "num_events"_a, "idx_subset"_a);

	auto c_chronological_interleaved =
	    py::class_<BinIteratorChronologicalInterleaved, BinIteratorRange>(
	        m, "BinIteratorChronologicalInterleaved");
	c_chronological_interleaved.def(py::init<bin_t, bin_t, bin_t>(),
	                                "num_subsets"_a, "num_events"_a,
	                                "idx_subset"_a);
}
}  // namespace yrt
