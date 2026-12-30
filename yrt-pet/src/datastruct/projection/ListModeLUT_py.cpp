/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/projection/ListModeLUT.hpp"

#include "yrt-pet/datastruct/projection/Histogram3D.hpp"
#include "yrt-pet/utils/ReconstructionUtils.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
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
	    { self.bind(ts, d1s, d2s, nullptr, nullptr); },
	    "timestamps"_a, "detector_ids1"_a, "detector_ids2"_a);

	c_alias.def(
	    "bind",
	    [](ListModeLUTAlias& self,
	       pybind11::array_t<timestamp_t, pybind11::array::c_style>* ts,
	       pybind11::array_t<det_id_t, pybind11::array::c_style>* d1s,
	       pybind11::array_t<det_id_t, pybind11::array::c_style>* d2s,
	       pybind11::array_t<float, pybind11::array::c_style>* tofs)
	    { self.bind(ts, d1s, d2s, tofs, nullptr); },
	    "timestamps"_a, "detector_ids1"_a, "detector_ids2"_a, "tofs_ps"_a);

	c_alias.def(
	    "bind",
	    [](ListModeLUTAlias& self,
	       pybind11::array_t<timestamp_t, pybind11::array::c_style>* ts,
	       pybind11::array_t<det_id_t, pybind11::array::c_style>* d1s,
	       pybind11::array_t<det_id_t, pybind11::array::c_style>* d2s,
	       pybind11::array_t<float, pybind11::array::c_style>* tofs,
	       pybind11::array_t<float, pybind11::array::c_style>* randoms)
	    { self.bind(ts, d1s, d2s, tofs, randoms); },
	    "timestamps"_a, "detector_ids1"_a, "detector_ids2"_a, "tofs_ps"_a,
	    "randoms"_a);

	c_alias.def(
	    "bindNoTOF",
	    [](ListModeLUTAlias& self,
	       pybind11::array_t<timestamp_t, pybind11::array::c_style>* ts,
	       pybind11::array_t<det_id_t, pybind11::array::c_style>* d1s,
	       pybind11::array_t<det_id_t, pybind11::array::c_style>* d2s,
	       pybind11::array_t<float, pybind11::array::c_style>* randoms)
	    { self.bind(ts, d1s, d2s, nullptr, randoms); },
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

void ListModeLUTAlias::bind(
    pybind11::array_t<timestamp_t, pybind11::array::c_style>* pp_timestamps,
    pybind11::array_t<det_id_t, pybind11::array::c_style>* pp_detectorIds1,
    pybind11::array_t<det_id_t, pybind11::array::c_style>* pp_detectorIds2,
    pybind11::array_t<float, pybind11::array::c_style>* pp_tof_ps,
    pybind11::array_t<float, pybind11::array::c_style>* pp_randoms)
{
	ssize_t count = 0;
	ASSERT_MSG(pp_timestamps != nullptr, "The timestamps array is null");
	const pybind11::buffer_info buffer1 = pp_timestamps->request();
	ASSERT_MSG(buffer1.ndim == 1,
	           "The timestamps array has to be 1-dimensional");
	ASSERT_MSG(buffer1.shape[0] > 0, "Timestamps array is empty");
	static_cast<Array1DAlias<timestamp_t>*>(mp_timestamps.get())
	    ->bind(reinterpret_cast<timestamp_t*>(buffer1.ptr), buffer1.shape[0]);
	count = buffer1.shape[0];

	ASSERT_MSG(pp_detectorIds1 != nullptr, "The detector_ids1 array is null");
	const pybind11::buffer_info buffer2 = pp_detectorIds1->request();
	ASSERT_MSG(buffer2.ndim == 1,
	           "The detector_ids1 array has to be 1-dimensional");
	ASSERT_MSG(
	    buffer2.shape[0] == count,
	    "detector_ids1 array is not of coherent size with the other arrays");
	static_cast<Array1DAlias<det_id_t>*>(mp_detectorId1.get())
	    ->bind(reinterpret_cast<det_id_t*>(buffer2.ptr), buffer2.shape[0]);

	ASSERT_MSG(pp_detectorIds2 != nullptr, "The detector_ids2 array is null");
	const pybind11::buffer_info buffer3 = pp_detectorIds2->request();
	ASSERT_MSG(buffer3.ndim == 1,
	           "The detector_ids2 array has to be 1-dimensional");
	ASSERT_MSG(
	    buffer3.shape[0] == count,
	    "detector_ids2 array is not of coherent size with the other arrays");
	static_cast<Array1DAlias<det_id_t>*>(mp_detectorId2.get())
	    ->bind(reinterpret_cast<det_id_t*>(buffer3.ptr), buffer3.shape[0]);

	if (pp_tof_ps != nullptr)
	{
		ASSERT_MSG(hasTOF(),
		           "The ListMode was not created with flag_tof at true");
		pybind11::buffer_info buffer = pp_tof_ps->request();
		ASSERT_MSG(buffer.ndim == 1, "The TOF array has to be 1-dimensional");
		ASSERT_MSG(buffer.shape[0] == count,
		           "TOF array is not of coherent size with the other arrays");
		static_cast<Array1DAlias<float>*>(mp_tof_ps.get())
		    ->bind(reinterpret_cast<float*>(buffer.ptr), buffer.shape[0]);
	}

	if (pp_randoms != nullptr)
	{
		ASSERT_MSG(hasRandomsEstimates(),
		           "The ListMode was not created with flag_randoms at true");
		pybind11::buffer_info buffer = pp_randoms->request();
		ASSERT_MSG(buffer.ndim == 1,
		           "The randoms estimates array has to be 1-dimensional");
		ASSERT_MSG(buffer.shape[0] == count,
		           "randoms estimates array is not of coherent size with the "
		           "other arrays");
		static_cast<Array1DAlias<float>*>(mp_randoms.get())
		    ->bind(reinterpret_cast<float*>(buffer.ptr), buffer.shape[0]);
	}
}
}  // namespace yrt
