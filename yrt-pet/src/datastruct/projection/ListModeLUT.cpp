/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/projection/ListModeLUT.hpp"

#include "yrt-pet/datastruct/projection/Histogram3D.hpp"
#include "yrt-pet/datastruct/scanner/Scanner.hpp"
#include "yrt-pet/utils/Assert.hpp"
#include "yrt-pet/utils/Globals.hpp"
#include "yrt-pet/utils/ReconstructionUtils.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

namespace yrt
{

ListModeLUT::ListModeLUT(const Scanner& pr_scanner) : ListMode(pr_scanner) {}

ListModeLUTOwned::ListModeLUTOwned(const Scanner& pr_scanner, bool p_flagTOF,
                                   bool p_flagRandoms)
    : ListModeLUT(pr_scanner)
{
	mp_timestamps = std::make_unique<Array1DOwned<timestamp_t>>();
	mp_detectorId1 = std::make_unique<Array1DOwned<det_id_t>>();
	mp_detectorId2 = std::make_unique<Array1DOwned<det_id_t>>();
	if (p_flagTOF)
	{
		mp_tof_ps = std::make_unique<Array1DOwned<float>>();
	}
	if (p_flagRandoms)
	{
		mp_randoms = std::make_unique<Array1DOwned<float>>();
	}
}

ListModeLUTOwned::ListModeLUTOwned(const Scanner& pr_scanner,
                                   const std::string& listMode_fname,
                                   bool p_flagTOF, bool p_flagRandoms)
    : ListModeLUTOwned(pr_scanner, p_flagTOF, p_flagRandoms)
{
	ListModeLUTOwned::readFromFile(listMode_fname);
}

ListModeLUTOwned::ListModeLUTOwned(const Scanner& pr_scanner,
                                   const std::string& listMode_fname,
                                   timestamp_t timeStart, timestamp_t timeStop,
                                   bool p_flagTOF, bool p_flagRandoms)
    : ListModeLUTOwned(pr_scanner, p_flagTOF, p_flagRandoms)
{
	ListModeLUTOwned::readFromFileBound(listMode_fname, timeStart, timeStop);
}

ListModeLUTAlias::ListModeLUTAlias(const Scanner& pr_scanner, bool p_flagTOF,
                                   bool p_flagRandoms)
    : ListModeLUT(pr_scanner)
{
	mp_timestamps = std::make_unique<Array1DAlias<timestamp_t>>();
	mp_detectorId1 = std::make_unique<Array1DAlias<det_id_t>>();
	mp_detectorId2 = std::make_unique<Array1DAlias<det_id_t>>();
	if (p_flagTOF)
	{
		mp_tof_ps = std::make_unique<Array1DAlias<float>>();
	}
	if (p_flagRandoms)
	{
		mp_randoms = std::make_unique<Array1DAlias<float>>();
	}
}

void ListModeLUTOwned::readFromFile(const std::string& listMode_fname)
{
	std::ifstream fin(listMode_fname, std::ios::in | std::ios::binary);

	if (!fin.good())
	{
		throw std::runtime_error("Error reading input file " + listMode_fname);
	}

	const det_id_t numDets = mr_scanner.getNumDets();
	const bool hasTOF = mp_tof_ps != nullptr;
	const bool hasRandoms = mp_randoms != nullptr;

	// first check that file has the right size:
	fin.seekg(0, std::ios::end);
	size_t end = fin.tellg();
	fin.seekg(0, std::ios::beg);
	size_t begin = fin.tellg();
	size_t fileSize_bytes = end - begin;
	int numFieldsPerEvent = 3;
	if (hasTOF)
	{
		numFieldsPerEvent++;
	}
	if (hasRandoms)
	{
		numFieldsPerEvent++;
	}

	size_t sizeOfAnEvent_bytes = numFieldsPerEvent * sizeof(float);
	if (fileSize_bytes <= 0 || (fileSize_bytes % sizeOfAnEvent_bytes) != 0)
	{
		throw std::runtime_error("Error: Input file has incorrect size in "
		                         "ListModeLUTOwned::readFromFile.");
	}

	// Allocate the memory
	size_t numEvents = fileSize_bytes / sizeOfAnEvent_bytes;
	size_t totalNumFields = fileSize_bytes / sizeof(float);
	allocate(numEvents);

	// Compute buffer size (No need to allocate more than needed)
	size_t bufferSize_fields = 1ull << 30;
	bufferSize_fields = std::min(totalNumFields, bufferSize_fields);

	// Read content of file
	auto buff = std::make_unique<uint32_t[]>(bufferSize_fields);
	auto buffPtr = buff.get();
	size_t eventStart = 0;
	while (eventStart < numEvents)
	{
		const size_t readSize_fields = std::min(
		    bufferSize_fields, numFieldsPerEvent * (numEvents - eventStart));
		const size_t readSize_bytes = (readSize_fields / numFieldsPerEvent) *
		                              numFieldsPerEvent * sizeof(float);
		const size_t readSize_events = readSize_fields / numFieldsPerEvent;

		fin.read(reinterpret_cast<char*>(buff.get()), readSize_bytes);

		util::parallelForChunked(
		    readSize_events, globals::getNumThreads(),
		    [eventStart, numFieldsPerEvent, numDets, buffPtr, hasTOF,
		     hasRandoms, this](size_t i, size_t /*tid*/)
		    {
			    const size_t eventPos = eventStart + i;
			    size_t bufferPos = numFieldsPerEvent * i;

			    const timestamp_t timestamp = buffPtr[bufferPos++];
			    const det_id_t d1 = buffPtr[bufferPos++];
			    const det_id_t d2 = buffPtr[bufferPos++];

			    if (CHECK_LIKELY(d1 < numDets && d2 < numDets))
			    {
				    (*mp_timestamps)[eventPos] = timestamp;
				    (*mp_detectorId1)[eventPos] = d1;
				    (*mp_detectorId2)[eventPos] = d2;
				    if (hasTOF)
				    {
					    std::memcpy(&mp_tof_ps->getRawPointer()[eventPos],
					                &buffPtr[bufferPos++], sizeof(float));
				    }
				    if (hasRandoms)
				    {
					    std::memcpy(&mp_randoms->getRawPointer()[eventPos],
					                &buffPtr[bufferPos++], sizeof(float));
				    }
			    }
			    else
			    {
				    throw std::invalid_argument(
				        "Detectors invalid in list-mode event " +
				        std::to_string(eventPos));
			    }
		    });
		eventStart += readSize_fields / numFieldsPerEvent;
	}
}

void ListModeLUTOwned::readFromFileBound(const std::string& listMode_fname,
                                         timestamp_t timeStart,
                                         timestamp_t timeStop)
{
	ASSERT_MSG(timeStart < timeStop, "Start time must be before stop time");

	std::ifstream fin(listMode_fname, std::ios::in | std::ios::binary);

	if (!fin.good())
	{
		throw std::runtime_error("Error reading input file " + listMode_fname);
	}

	const det_id_t numDets = mr_scanner.getNumDets();
	const bool hasTOF = mp_tof_ps != nullptr;
	const bool hasRandoms = mp_randoms != nullptr;

	fin.seekg(0, std::ios::end);
	size_t end = fin.tellg();
	fin.seekg(0, std::ios::beg);
	size_t begin = fin.tellg();
	size_t fileSize_bytes = end - begin;
	int numFieldsPerEvent = 3;
	if (hasTOF)
	{
		numFieldsPerEvent++;
	}
	if (hasRandoms)
	{
		numFieldsPerEvent++;
	}

	size_t sizeOfAnEvent_bytes = numFieldsPerEvent * sizeof(float);
	if (fileSize_bytes <= 0 || (fileSize_bytes % sizeOfAnEvent_bytes) != 0)
	{
		throw std::runtime_error("Error: Input file has incorrect size in "
		                         "ListModeLUTOwned::readFromFileBound.");
	}

	size_t totalNumEvents = fileSize_bytes / sizeOfAnEvent_bytes;
	size_t totalNumFields = fileSize_bytes / sizeof(float);
	ASSERT_MSG(totalNumEvents > 0, "The number of events seems to be zero...");

	// Gather last event and first event to know the scan duration
	auto eventBuffer = std::make_unique<uint32_t[]>(numFieldsPerEvent);
	static_assert(sizeof(timestamp_t) == sizeof(uint32_t));

	fin.read(reinterpret_cast<char*>(eventBuffer.get()),
	         numFieldsPerEvent * sizeof(float));
	timestamp_t firstTimestamp = eventBuffer[0];

	fin.seekg(-static_cast<std::streamoff>(numFieldsPerEvent * sizeof(float)),
	          std::ios::end);
	fin.read(reinterpret_cast<char*>(eventBuffer.get()),
	         numFieldsPerEvent * sizeof(float));
	timestamp_t lastTimestamp = eventBuffer[0];

	// Compute ratio of "timeStop - timeStart" to scan duration in order to
	//  gather an estimate of the number of events
	timestamp_t timeDuration = lastTimestamp - firstTimestamp;
	ASSERT_MSG(
	    timeDuration > 0,
	    "There seems to be a problem in the timestamps of the list-mode");
	timestamp_t filterDuration = timeStop - timeStart;

	size_t reservedSize = 0;
	if (timeDuration > 0 && filterDuration > 0)
	{
		double fraction = static_cast<double>(filterDuration) /
		                  static_cast<double>(timeDuration);
		reservedSize = static_cast<size_t>(totalNumEvents * fraction);
	}
	reservedSize = std::max(reservedSize, static_cast<size_t>(1 << 24));

	std::vector<uint32_t> timestamps;
	std::vector<uint32_t> detector1;
	std::vector<uint32_t> detector2;
	std::vector<float> tofValues;
	std::vector<float> randomsValues;

	timestamps.reserve(reservedSize);
	detector1.reserve(reservedSize);
	detector2.reserve(reservedSize);
	if (hasTOF)
	{
		tofValues.reserve(reservedSize);
	}
	if (hasRandoms)
	{
		randomsValues.reserve(reservedSize);
	}

	fin.seekg(0, std::ios::beg);

	size_t bufferSize_fields = 1ull << 30;
	bufferSize_fields = std::min(totalNumFields, bufferSize_fields);
	auto buff = std::make_unique<uint32_t[]>(bufferSize_fields);

	size_t posStart_event = 0;
	while (posStart_event < totalNumEvents)
	{
		const size_t readSize_fields =
		    std::min(bufferSize_fields,
		             numFieldsPerEvent * (totalNumEvents - posStart_event));
		const size_t readSize_bytes = (readSize_fields / numFieldsPerEvent) *
		                              numFieldsPerEvent * sizeof(float);
		const size_t readSize_events = readSize_fields / numFieldsPerEvent;

		fin.read(reinterpret_cast<char*>(buff.get()), readSize_bytes);

		for (size_t i = 0; i < readSize_events; i++)
		{
			size_t bufferPos_fields = numFieldsPerEvent * i;
			timestamp_t timestamp = buff[bufferPos_fields];

			if (timestamp >= timeStart && timestamp < timeStop)
			{
				const det_id_t d1 = buff[bufferPos_fields + 1];
				const det_id_t d2 = buff[bufferPos_fields + 2];

				if (CHECK_LIKELY(d1 < numDets && d2 < numDets))
				{
					timestamps.push_back(timestamp);
					detector1.push_back(d1);
					detector2.push_back(d2);
					if (hasTOF)
					{
						float tofVal;
						std::memcpy(&tofVal, &buff[bufferPos_fields + 3],
						            sizeof(float));
						tofValues.push_back(tofVal);
					}
					if (hasRandoms)
					{
						size_t tofOffset = hasTOF ? 1 : 0;
						float randVal;
						std::memcpy(&randVal,
						            &buff[bufferPos_fields + 3 + tofOffset],
						            sizeof(float));
						randomsValues.push_back(randVal);
					}
				}
				else
				{
					throw std::invalid_argument(
					    "Detectors invalid in list-mode event " +
					    std::to_string(posStart_event + i));
				}
			}
		}
		posStart_event += readSize_fields / numFieldsPerEvent;
	}

	size_t numEvents = timestamps.size();


	ASSERT_MSG(numEvents > 0, "The number of events seems to be zero...");
	allocate(numEvents);

	std::memcpy(mp_timestamps->getRawPointer(), timestamps.data(),
	            numEvents * sizeof(timestamp_t));
	std::memcpy(mp_detectorId1->getRawPointer(), detector1.data(),
	            numEvents * sizeof(det_id_t));
	std::memcpy(mp_detectorId2->getRawPointer(), detector2.data(),
	            numEvents * sizeof(det_id_t));

	if (hasTOF)
	{
		std::memcpy(mp_tof_ps->getRawPointer(), tofValues.data(),
		            numEvents * sizeof(float));
	}
	if (hasRandoms)
	{
		std::memcpy(mp_randoms->getRawPointer(), randomsValues.data(),
		            numEvents * sizeof(float));
	}
}

void ListModeLUT::writeToFile(const std::string& listMode_fname) const
{
	const bool hasTOF = mp_tof_ps != nullptr;
	const bool hasRandoms = mp_randoms != nullptr;
	int numFields = 3;
	if (hasTOF)
	{
		numFields++;
	}
	if (hasRandoms)
	{
		numFields++;
	}

	const size_t numEvents = count();
	std::ofstream file;
	file.open(listMode_fname.c_str(), std::ios::binary | std::ios::out);

	size_t bufferSize = 1ull << 30;
	const size_t maxBufferSize = numFields * numEvents;
	bufferSize = std::min(bufferSize, maxBufferSize);
	auto buff = std::make_unique<uint32_t[]>(bufferSize);
	// This is done assuming that "int" and "float" are of the same size
	// (4bytes)
	size_t posStart = 0;
	while (posStart < numEvents)
	{
		const size_t writeSize =
		    std::min(bufferSize, numFields * (numEvents - posStart));
		for (size_t i = 0; i < writeSize / numFields; i++)
		{
			size_t bufferPos = numFields * i;

			buff[bufferPos++] = mp_timestamps->getFlat(posStart + i);
			buff[bufferPos++] = mp_detectorId1->getFlat(posStart + i);
			buff[bufferPos++] = mp_detectorId2->getFlat(posStart + i);
			if (hasTOF)
			{
				std::memcpy(&buff[bufferPos++],
				            &mp_tof_ps->getRawPointer()[posStart + i],
				            sizeof(float));
			}
			if (hasRandoms)
			{
				std::memcpy(&buff[bufferPos++],
				            &mp_randoms->getRawPointer()[posStart + i],
				            sizeof(float));
			}
		}
		file.write(reinterpret_cast<char*>(buff.get()),
		           (writeSize / numFields) * numFields * sizeof(uint32_t));
		posStart += writeSize / numFields;
	}
	file.close();
}

void ListModeLUT::addLORMotion(const std::shared_ptr<LORMotion>& pp_lorMotion)
{
	ASSERT_MSG(isMemoryValid(), "List-mode data not allocated yet");
	ListMode::addLORMotion(pp_lorMotion);
}

bool ListModeLUT::isMemoryValid() const
{
	return mp_timestamps->getRawPointer() != nullptr;
}

timestamp_t ListModeLUT::getTimestamp(bin_t eventId) const
{
	return (*mp_timestamps)[eventId];
}

size_t ListModeLUT::count() const
{
	return mp_timestamps->getSize(0);
}

bool ListModeLUT::isUniform() const
{
	return true;
}

void ListModeLUT::setTimestampOfEvent(bin_t eventId, timestamp_t ts)
{
	(*mp_timestamps)[eventId] = ts;
}

void ListModeLUT::setDetectorId1OfEvent(bin_t eventId, det_id_t d1)
{
	(*mp_detectorId1)[eventId] = d1;
}

void ListModeLUT::setDetectorId2OfEvent(bin_t eventId, det_id_t d2)
{
	(*mp_detectorId2)[eventId] = d2;
}

void ListModeLUT::setDetectorIdsOfEvent(bin_t eventId, det_id_t d1, det_id_t d2)
{
	(*mp_detectorId1)[eventId] = d1;
	(*mp_detectorId2)[eventId] = d2;
}

void ListModeLUT::setTOFValueOfEvent(bin_t eventId, float tofValue)
{
	ASSERT_MSG(hasTOF(), "TOF not enabled in the list-mode");
	(*mp_tof_ps)[eventId] = tofValue;
}

void ListModeLUT::setRandomsEstimateOfEvent(bin_t eventId, float randoms)
{
	ASSERT_MSG(hasRandomsEstimates(), "Randoms not enabled in the list-mode");
	(*mp_randoms)[eventId] = randoms;
}

Array1DBase<timestamp_t>* ListModeLUT::getTimestampArrayPtr() const
{
	return mp_timestamps.get();
}

Array1DBase<det_id_t>* ListModeLUT::getDetector1ArrayPtr() const
{
	return mp_detectorId1.get();
}

Array1DBase<det_id_t>* ListModeLUT::getDetector2ArrayPtr() const
{
	return mp_detectorId2.get();
}

Array1DBase<float>* ListModeLUT::getTOFArrayPtr() const
{
	return mp_tof_ps.get();
}

Array1DBase<float>* ListModeLUT::getRandomsEstimatesArrayPtr() const
{
	return mp_randoms.get();
}

Line3D ListModeLUT::getNativeLORFromId(bin_t eventId) const
{
	return util::getNativeLOR(mr_scanner, *this, eventId);
}

bool ListModeLUT::hasTOF() const
{
	return mp_tof_ps != nullptr;
}

void ListModeLUTOwned::allocate(size_t numEvents)
{
	ASSERT_MSG(numEvents > 0,
	           "Number of events to allocate must be larger than zero");
	static_cast<Array1DOwned<timestamp_t>*>(mp_timestamps.get())
	    ->allocate(numEvents);
	static_cast<Array1DOwned<det_id_t>*>(mp_detectorId1.get())
	    ->allocate(numEvents);
	static_cast<Array1DOwned<det_id_t>*>(mp_detectorId2.get())
	    ->allocate(numEvents);
	if (hasTOF())
	{
		static_cast<Array1DOwned<float>*>(mp_tof_ps.get())->allocate(numEvents);
	}
	if (hasRandomsEstimates())
	{
		static_cast<Array1DOwned<float>*>(mp_randoms.get())
		    ->allocate(numEvents);
	}
}

det_id_t ListModeLUT::getDetector1(bin_t eventId) const
{
	return (*mp_detectorId1)[eventId];
}

det_id_t ListModeLUT::getDetector2(bin_t eventId) const
{
	return (*mp_detectorId2)[eventId];
}

float ListModeLUT::getTOFValue(bin_t eventId) const
{
	return (*mp_tof_ps)[eventId];
}

float ListModeLUT::getTOFValue_safe(bin_t eventId) const
{
	ASSERT_MSG(hasTOF(), "The given ListMode does not have any TOF values");
	return getTOFValue(eventId);
}

bool ListModeLUT::hasRandomsEstimates() const
{
	return mp_randoms != nullptr;
}

float ListModeLUT::getRandomsEstimate(bin_t eventId) const
{
	return (*mp_randoms)[eventId];
}

float ListModeLUT::getRandomsEstimate_safe(bin_t eventId) const
{
	ASSERT_MSG(mp_randoms != nullptr,
	           "The given ListMode does not have randoms estimates");
	return getRandomsEstimate(eventId);
}

void ListModeLUTAlias::bind(ListModeLUT* listMode)
{
	bind(listMode->getTimestampArrayPtr(), listMode->getDetector1ArrayPtr(),
	     listMode->getDetector2ArrayPtr(), listMode->getTOFArrayPtr(),
	     listMode->getRandomsEstimatesArrayPtr());
}

void ListModeLUTAlias::bind(const Array1DBase<timestamp_t>* pp_timestamps,
                            const Array1DBase<det_id_t>* pp_detector_ids1,
                            const Array1DBase<det_id_t>* pp_detectorIds2,
                            const Array1DBase<float>* pp_tof_ps,
                            const Array1DBase<float>* pp_randoms)
{
	static_cast<Array1DAlias<timestamp_t>*>(mp_timestamps.get())
	    ->bind(*pp_timestamps);
	if (mp_timestamps->getRawPointer() == nullptr)
		throw std::runtime_error("The timestamps array could not be bound");

	static_cast<Array1DAlias<det_id_t>*>(mp_detectorId1.get())
	    ->bind(*pp_detector_ids1);
	if (mp_detectorId1->getRawPointer() == nullptr)
		throw std::runtime_error("The detector_ids1 array could not be bound");

	static_cast<Array1DAlias<det_id_t>*>(mp_detectorId2.get())
	    ->bind(*pp_detectorIds2);
	if (mp_detectorId2->getRawPointer() == nullptr)
		throw std::runtime_error("The detector_ids2 array could not be bound");

	if (pp_tof_ps != nullptr)
	{
		ASSERT_MSG(hasTOF(),
		           "The list-mode was initialized without TOF enabled");
		static_cast<Array1DAlias<float>*>(mp_tof_ps.get())->bind(*pp_tof_ps);
		if (mp_tof_ps->getRawPointer() == nullptr)
			throw std::runtime_error("The tof_ps array could not be bound");
	}

	if (pp_randoms != nullptr)
	{
		ASSERT_MSG(hasRandomsEstimates(),
		           "The list-mode was initialized without Randoms enabled");
		static_cast<Array1DAlias<float>*>(mp_randoms.get())->bind(*pp_randoms);
		if (mp_randoms->getRawPointer() == nullptr)
			throw std::runtime_error(
			    "The randoms estimates array could not be bound");
	}
}

std::unique_ptr<ProjectionData>
    ListModeLUTOwned::create(const Scanner& scanner,
                             const std::string& filename,
                             const io::OptionsResult& options)
{
	const auto flagTOFVariant = options.at("flag_tof");
	bool flagTOF = false;
	if (!std::holds_alternative<std::monostate>(flagTOFVariant))
	{
		ASSERT(std::holds_alternative<bool>(flagTOFVariant));
		flagTOF = std::get<bool>(flagTOFVariant);
	}

	const auto flagRandomsVariant = options.at("flag_randoms");
	bool flagRandoms = false;
	if (!std::holds_alternative<std::monostate>(flagRandomsVariant))
	{
		ASSERT(std::holds_alternative<bool>(flagRandomsVariant));
		flagRandoms = std::get<bool>(flagRandomsVariant);
	}

	const auto timeStartVariant = options.at("time_start");
	timestamp_t timeStart = 0u;
	if (!std::holds_alternative<std::monostate>(timeStartVariant))
	{
		ASSERT(std::holds_alternative<int>(timeStartVariant));
		timeStart = std::get<int>(timeStartVariant);
	}

	const auto timeStopVariant = options.at("time_stop");
	timestamp_t timeStop = ListModeLUT::DefaultStopTime;
	if (!std::holds_alternative<std::monostate>(timeStopVariant))
	{
		ASSERT(std::holds_alternative<int>(timeStopVariant));
		timeStop = std::get<int>(timeStopVariant);
	}

	if (timeStart == 0 && timeStop == ListModeLUT::DefaultStopTime)
	{
		return std::make_unique<ListModeLUTOwned>(scanner, filename, flagTOF,
		                                          flagRandoms);
	}
	else
	{
		return std::make_unique<ListModeLUTOwned>(
		    scanner, filename, timeStart, timeStop, flagTOF, flagRandoms);
	}
}

plugin::OptionsListPerPlugin ListModeLUTOwned::getOptions()
{
	return {
	    {"time_start",
	     {"Start time (in ms) from which to start reading the file (inclusive)",
	      io::TypeOfArgument::INT}},
	    {"time_stop",
	     {"Stop time (in ms) from which to stop reading the file (exclusive)",
	      io::TypeOfArgument::INT}},
	    {"flag_tof", {"Flag for reading TOF column", io::TypeOfArgument::BOOL}},
	    {"flag_randoms",
	     {"Flag for reading Randoms estimates column",
	      io::TypeOfArgument::BOOL}}};
}

REGISTER_PROJDATA_PLUGIN("LM", ListModeLUTOwned, ListModeLUTOwned::create,
                         ListModeLUTOwned::getOptions)

}  // namespace yrt
