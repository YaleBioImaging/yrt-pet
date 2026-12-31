/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/projection/DynamicFraming.hpp"
#include <pybind11/numpy.h>
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_dynaming_framing(py::module& m)
{
	auto c = py::class_<DynamicFraming, std::shared_ptr<DynamicFraming>>(
	    m, "DynamicFraming");

	c.def(py::init(
	          [](pybind11::array_t<timestamp_t, pybind11::array::c_style>&
	                 p_frameTimestamps)
	          {
		          pybind11::buffer_info buffer = p_frameTimestamps.request();
		          if (buffer.ndim != 1)
		          {
			          throw std::invalid_argument(
			              "The frames buffer has to be 1-dimensional");
		          }

		          size_t n = buffer.shape[0];
		          std::vector<timestamp_t> v(n);
		          std::memcpy(v.data(), buffer.ptr, n * sizeof(timestamp_t));
		          return std::make_shared<DynamicFraming>(v);
	          }),
	      "frame_timestamps"_a);
	c.def(py::init<size_t>(), "num_frames"_a);
	c.def(py::init<const std::string&>(), "fname"_a);
	c.def("__repr__",
	      [](const DynamicFraming& self)
	      {
		      std::stringstream ss;
		      for (frame_t f = 0; f < static_cast<frame_t>(self.getNumFrames());
		           f++)
		      {
			      ss << self.getStartingTimestamp(f) << "\n";
		      }
		      ss << self.getLastTimestamp() << std::endl;
		      return ss.str();
	      });

	c.def("writeToFile", &DynamicFraming::writeToFile, "fname"_a);
	c.def("readFromFile", &DynamicFraming::readFromFile, "fname"_a);

	c.def("getNumFrames", &DynamicFraming::getNumFrames,
	      "Return the number of frames");
	c.def("getDuration", &DynamicFraming::getDuration, "frame"_a,
	      "Return the timestamp of the frame \"frame\" minus the subsequent "
	      "timestamp");
	c.def("getTotalDuration", &DynamicFraming::getTotalDuration,
	      "Return the last timestamp minus the first timestamp");
	c.def(
	    "getNumTimestamps", &DynamicFraming::getNumTimestamps,
	    "Different from \"getNumFrames\" as this includes the last timestamp");
	c.def("getLastTimestamp", &DynamicFraming::getLastTimestamp,
	      "Return the last timestamp");
	c.def("setStartingTimestamp", &DynamicFraming::setStartingTimestamp,
	      "frame"_a, "timestamp"_a,
	      "Set the timestamp at which the frame \"frame\" starts");
	c.def("setLastTimestamp", &DynamicFraming::setLastTimestamp, "timestamp"_a,
	      "Set the timestamp at which the entire dynamic framing ends");
	c.def("isValid", &DynamicFraming::isValid,
	      "Validate the chronological order of the timestamps");
	c.def("getStartingTimestamp", &DynamicFraming::getStartingTimestamp,
	      "frame"_a, "Get the timestamp at which a frame starts");
	c.def("getStoppingTimestamp", &DynamicFraming::getStoppingTimestamp,
	      "frame"_a, "Get the timestamp at which a frame ends");
}
}  // namespace yrt
