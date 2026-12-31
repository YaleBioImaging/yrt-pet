/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/projection/ListModeLUT.hpp"

#include "yrt-pet/datastruct/projection/Histogram3D.hpp"
#include "yrt-pet/utils/ReconstructionUtils.hpp"

#include <pybind11/numpy.h>
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{

template <typename T>
Array1DAlias<T> numpyArrayToAlias(py::array_t<T, py::array::c_style>* arr)
{
	ASSERT_MSG(arr != nullptr, "The given numpy array is null");
	const py::buffer_info buffer = arr->request();
	ASSERT_MSG(buffer.ndim == 1, "The given numpy array has to be 1-dimensional");
	Array1DAlias<T> alias;
	alias.bind(reinterpret_cast<T*>(buffer.ptr), buffer.shape[0]);
	return alias;
}

void py_setup_listmodelut(py::module& m)
{
	auto c = py::class_<ListModeLUT, ListMode>(m, "ListModeLUT");

	c.def("getTOFValue", &ListModeLUT::getTOFValue_safe);
	c.def("getRandomsEstimate", &ListModeLUT::getRandomsEstimate_safe);

	c.def("setDetectorId1OfEvent", &ListModeLUT::setDetectorId1OfEvent,
	      "event_id"_a, "d1"_a);
	c.def("setDetectorId2OfEvent", &ListModeLUT::setDetectorId2OfEvent,
	      "event_id"_a, "d2"_a);
	c.def("setDetectorIdsOfEvent", &ListModeLUT::setDetectorIdsOfEvent,
	      "event_id"_a, "d1"_a, "d2"_a);
	c.def("setTimestampOfEvent", &ListModeLUT::setTimestampOfEvent,
	      "event_id"_a, "timestamp"_a);
	c.def("setTOFValueOfEvent", &ListModeLUT::setTOFValueOfEvent, "event_id"_a,
	      "tof_value"_a);

	c.def("getTimestampArray",
	      [](const ListModeLUT& self) -> py::array_t<timestamp_t>
	      {
		      Array1DBase<timestamp_t>* arr = self.getTimestampArrayPtr();
		      auto buf_info = py::buffer_info(
		          arr->getRawPointer(), sizeof(timestamp_t),
		          py::format_descriptor<timestamp_t>::format(), 1,
		          {arr->getSizeTotal()}, {sizeof(timestamp_t)});
		      return py::array_t<timestamp_t>(buf_info);
	      });
	c.def("getDetector1Array",
	      [](const ListModeLUT& self) -> py::array_t<det_id_t>
	      {
		      Array1DBase<det_id_t>* arr = self.getDetector1ArrayPtr();
		      auto buf_info =
		          py::buffer_info(arr->getRawPointer(), sizeof(det_id_t),
		                          py::format_descriptor<det_id_t>::format(), 1,
		                          {arr->getSizeTotal()}, {sizeof(det_id_t)});
		      return py::array_t<det_id_t>(buf_info);
	      });
	c.def("getDetector2Array",
	      [](const ListModeLUT& self) -> py::array_t<det_id_t>
	      {
		      Array1DBase<det_id_t>* arr = self.getDetector2ArrayPtr();
		      auto buf_info =
		          py::buffer_info(arr->getRawPointer(), sizeof(det_id_t),
		                          py::format_descriptor<det_id_t>::format(), 1,
		                          {arr->getSizeTotal()}, {sizeof(det_id_t)});
		      return py::array_t<det_id_t>(buf_info);
	      });
	c.def("getTOFArray",
	      [](const ListModeLUT& self) -> py::array_t<float>
	      {
		      ASSERT_MSG(self.hasTOF(),
		                 "ListModeLUT object does not hold TOF information");
		      Array1DBase<float>* arr = self.getTOFArrayPtr();
		      auto buf_info =
		          py::buffer_info(arr->getRawPointer(), sizeof(float),
		                          py::format_descriptor<float>::format(), 1,
		                          {arr->getSizeTotal()}, {sizeof(float)});
		      return py::array_t<float>(buf_info);
	      });
	c.def("getRandomsEstimatesArray",
	      [](const ListModeLUT& self) -> py::array_t<float>
	      {
		      ASSERT_MSG(self.hasRandomsEstimates(),
		                 "ListModeLUT object does not hold randoms estimates");
		      Array1DBase<float>* arr = self.getRandomsEstimatesArrayPtr();
		      auto buf_info =
		          py::buffer_info(arr->getRawPointer(), sizeof(float),
		                          py::format_descriptor<float>::format(), 1,
		                          {arr->getSizeTotal()}, {sizeof(float)});
		      return py::array_t<float>(buf_info);
	      });

	c.def("isMemoryValid", &ListModeLUT::isMemoryValid);

	c.def("writeToFile", &ListModeLUT::writeToFile, "filename"_a);
	c.def("getNativeLORFromId", &ListModeLUT::getNativeLORFromId, "event_id"_a);

	auto c_alias =
	    py::class_<ListModeLUTAlias, ListModeLUT>(m, "ListModeLUTAlias");
	c_alias.def(py::init<const Scanner&, bool, bool>(), "scanner"_a,
	            "flag_tof"_a = false, "flag_randoms"_a = false);

	c_alias.def(
	    "bind",
	    [](ListModeLUTAlias& self,
	       pybind11::array_t<timestamp_t, pybind11::array::c_style>* ts,
	       pybind11::array_t<det_id_t, pybind11::array::c_style>* d1s,
	       pybind11::array_t<det_id_t, pybind11::array::c_style>* d2s)
	    {
		    Array1DAlias<timestamp_t> tsAlias = numpyArrayToAlias(ts);
		    Array1DAlias<det_id_t> d1Alias = numpyArrayToAlias(d1s);
		    Array1DAlias<det_id_t> d2Alias = numpyArrayToAlias(d2s);
		    self.bind(&tsAlias, &d1Alias, &d2Alias);
	    },
	    "timestamps"_a, "detector_ids1"_a, "detector_ids2"_a);

	c_alias.def(
	    "bind",
	    [](ListModeLUTAlias& self,
	       pybind11::array_t<timestamp_t, pybind11::array::c_style>* ts,
	       pybind11::array_t<det_id_t, pybind11::array::c_style>* d1s,
	       pybind11::array_t<det_id_t, pybind11::array::c_style>* d2s,
	       pybind11::array_t<float, pybind11::array::c_style>* tofs)
	    {
		    Array1DAlias<timestamp_t> tsAlias = numpyArrayToAlias(ts);
		    Array1DAlias<det_id_t> d1Alias = numpyArrayToAlias(d1s);
		    Array1DAlias<det_id_t> d2Alias = numpyArrayToAlias(d2s);
		    Array1DAlias<float> tofAlias = numpyArrayToAlias(tofs);
		    self.bind(&tsAlias, &d1Alias, &d2Alias, &tofAlias);
	    },
	    "timestamps"_a, "detector_ids1"_a, "detector_ids2"_a, "tofs_ps"_a);

	c_alias.def(
	    "bind",
	    [](ListModeLUTAlias& self,
	       pybind11::array_t<timestamp_t, pybind11::array::c_style>* ts,
	       pybind11::array_t<det_id_t, pybind11::array::c_style>* d1s,
	       pybind11::array_t<det_id_t, pybind11::array::c_style>* d2s,
	       pybind11::array_t<float, pybind11::array::c_style>* tofs,
	       pybind11::array_t<float, pybind11::array::c_style>* randoms)
	    {
		    Array1DAlias<timestamp_t> tsAlias = numpyArrayToAlias(ts);
		    Array1DAlias<det_id_t> d1Alias = numpyArrayToAlias(d1s);
		    Array1DAlias<det_id_t> d2Alias = numpyArrayToAlias(d2s);
		    Array1DAlias<float> tofAlias = numpyArrayToAlias(tofs);
		    Array1DAlias<float> randomsAlias = numpyArrayToAlias(randoms);
		    self.bind(&tsAlias, &d1Alias, &d2Alias, &tofAlias, &randomsAlias);
	    },
	    "timestamps"_a, "detector_ids1"_a, "detector_ids2"_a, "tofs_ps"_a,
	    "randoms"_a);

	c_alias.def(
	    "bindNoTOF",
	    [](ListModeLUTAlias& self,
	       pybind11::array_t<timestamp_t, pybind11::array::c_style>* ts,
	       pybind11::array_t<det_id_t, pybind11::array::c_style>* d1s,
	       pybind11::array_t<det_id_t, pybind11::array::c_style>* d2s,
	       pybind11::array_t<float, pybind11::array::c_style>* randoms)
	    {
		    Array1DAlias<timestamp_t> tsAlias = numpyArrayToAlias(ts);
		    Array1DAlias<det_id_t> d1Alias = numpyArrayToAlias(d1s);
		    Array1DAlias<det_id_t> d2Alias = numpyArrayToAlias(d2s);
		    Array1DAlias<float> randomsAlias = numpyArrayToAlias(randoms);
		    self.bind(&tsAlias, &d1Alias, &d2Alias, nullptr, &randomsAlias);
	    },
	    "timestamps"_a, "detector_ids1"_a, "detector_ids2"_a, "randoms"_a,
	    "Same function for binding as the other, but for binding with randoms "
	    "and without TOF");

	auto c_owned =
	    py::class_<ListModeLUTOwned, ListModeLUT>(m, "ListModeLUTOwned");
	c_owned.def(py::init<const Scanner&, bool, bool>(), "scanner"_a,
	            "flag_tof"_a = false, "flag_randoms"_a = false);
	c_owned.def(py::init<const Scanner&, const std::string&, bool, bool>(),
	            "scanner"_a, "listmode_fname"_a, "flag_tof"_a = false,
	            "flag_randoms"_a = false);
	c_owned.def(py::init<const Scanner&, const std::string&, timestamp_t,
	                     timestamp_t, bool, bool>(),
	            "scanner"_a, "listmode_fname"_a, "time_start"_a, "time_stop"_a,
	            "flag_tof"_a = false, "flag_randoms"_a = false);
	c_owned.def("readFromFile", &ListModeLUTOwned::readFromFile,
	            "listmode_fname"_a);
	c_owned.def("readFromFileBound", &ListModeLUTOwned::readFromFileBound,
	            "listmode_fname"_a, "time_start"_a, "time_stop"_a);
	c_owned.def("allocate", &ListModeLUTOwned::allocate, "num_events"_a);
	c_owned.def(
	    "fromHistogram3D",
	    [](ListModeLUTOwned* self, const Histogram3D* histo, size_t num_events)
	    { util::histogram3DToListModeLUT(histo, self, num_events); }, "histo"_a,
	    "num_events"_a);
}
}  // namespace yrt
