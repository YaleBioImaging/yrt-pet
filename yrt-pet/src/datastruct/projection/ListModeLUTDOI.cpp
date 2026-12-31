/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/projection/ListModeLUTDOI.hpp"

#include "yrt-pet/datastruct/scanner/Scanner.hpp"
#include "yrt-pet/utils/Assert.hpp"

#include <cmath>
#include <cstring>
#include <memory>

namespace yrt
{

ListModeLUTDOI::ListModeLUTDOI(const Scanner& pr_scanner, int numLayers)
    : ListModeLUT(pr_scanner), m_numLayers(numLayers)
{
}

ListModeLUTDOIOwned::ListModeLUTDOIOwned(const Scanner& pr_scanner,
                                         bool p_flagTOF, bool p_flagRandoms,
                                         int numLayers)
    : ListModeLUTDOI(pr_scanner, numLayers)
{
	mp_timestamps = std::make_unique<Array1DOwned<timestamp_t>>();
	mp_detectorId1 = std::make_unique<Array1DOwned<det_id_t>>();
	mp_detectorId2 = std::make_unique<Array1DOwned<det_id_t>>();
	mp_doi1 = std::make_unique<Array1DOwned<unsigned char>>();
	mp_doi2 = std::make_unique<Array1DOwned<unsigned char>>();
	if (p_flagTOF)
	{
		mp_tof_ps = std::make_unique<Array1DOwned<float>>();
	}
	if (p_flagRandoms)
	{
		mp_randoms = std::make_unique<Array1DOwned<float>>();
	}
}

ListModeLUTDOIOwned::ListModeLUTDOIOwned(const Scanner& pr_scanner,
                                         const std::string& listMode_fname,
                                         bool p_flagTOF, bool p_flagRandoms,
                                         int numLayers)
    : ListModeLUTDOIOwned(pr_scanner, p_flagTOF, p_flagRandoms, numLayers)
{
	readFromFile(listMode_fname);
}

ListModeLUTDOIOwned::ListModeLUTDOIOwned(const Scanner& pr_scanner,
                                         const std::string& listMode_fname,
                                         timestamp_t timeStart,
                                         timestamp_t timeStop, bool p_flagTOF,
                                         bool p_flagRandoms, int numLayers)
    : ListModeLUTDOIOwned(pr_scanner, p_flagTOF, p_flagRandoms, numLayers)
{
	readFromFileBound(listMode_fname, timeStart, timeStop);
}

ListModeLUTDOIAlias::ListModeLUTDOIAlias(const Scanner& pr_scanner,
                                         bool p_flagTOF, bool p_flagRandoms,
                                         int numLayers)
    : ListModeLUTDOI(pr_scanner, numLayers)
{
	mp_timestamps = std::make_unique<Array1DAlias<timestamp_t>>();
	mp_detectorId1 = std::make_unique<Array1DAlias<det_id_t>>();
	mp_detectorId2 = std::make_unique<Array1DAlias<det_id_t>>();
	mp_doi1 = std::make_unique<Array1DAlias<unsigned char>>();
	mp_doi2 = std::make_unique<Array1DAlias<unsigned char>>();
	if (p_flagTOF)
	{
		mp_tof_ps = std::make_unique<Array1DAlias<float>>();
	}
	if (p_flagRandoms)
	{
		mp_randoms = std::make_unique<Array1DAlias<float>>();
	}
}

void ListModeLUTDOIOwned::readFromFile(const std::string& listMode_fname)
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
	size_t fileSize = end - begin;
	int numFields = 3;  // Number of 4-byte fields
	if (hasTOF)
	{
		numFields++;
	}
	if (hasRandoms)
	{
		numFields++;
	}

	size_t sizeOfAnEvent =
	    numFields * sizeof(float) + 2 * sizeof(unsigned char);
	if (fileSize <= 0 || (fileSize % sizeOfAnEvent) != 0)
	{
		throw std::runtime_error("Error: Input file has incorrect size in "
		                         "ListModeLUTDOIOwned::readFromFile.");
	}

	// Allocate the memory
	size_t numEvents = fileSize / sizeOfAnEvent;
	allocate(numEvents);

	// Read content of file
	size_t numEventsBatch = 1ull << 15;
	auto buff =
	    std::make_unique<unsigned char[]>(numEventsBatch * sizeOfAnEvent);
	auto buffPtr = buff.get();
	size_t eventStart = 0;
	while (eventStart < numEvents)
	{
		size_t numEventsBatchCurr =
		    std::min(numEventsBatch, numEvents - eventStart);
		size_t readSize = numEventsBatchCurr * sizeOfAnEvent;
		fin.read((char*)buff.get(), readSize);

		util::parallelForChunked(
		    numEventsBatchCurr, globals::getNumThreads(),
		    [eventStart, sizeOfAnEvent, buffPtr, numDets, hasTOF, hasRandoms,
		     this](size_t i, size_t /*tid*/)
		    {
			    const size_t eventPos = eventStart + i;
			    size_t bufferPos = sizeOfAnEvent * i;

			    const timestamp_t timestamp =
			        *reinterpret_cast<timestamp_t*>(&(buffPtr[bufferPos]));
			    bufferPos += sizeof(timestamp_t);

			    const det_id_t d1 =
			        *(reinterpret_cast<det_id_t*>(&(buffPtr[bufferPos])));
			    bufferPos += sizeof(det_id_t);

			    const unsigned char doi1 = buffPtr[bufferPos];
			    bufferPos += sizeof(unsigned char);

			    const det_id_t d2 =
			        *(reinterpret_cast<det_id_t*>(&(buffPtr[bufferPos])));
			    bufferPos += sizeof(det_id_t);

			    const unsigned char doi2 = buffPtr[bufferPos];
			    bufferPos += sizeof(unsigned char);

			    if (CHECK_LIKELY(d1 < numDets && d2 < numDets))
			    {
				    (*mp_timestamps)[eventPos] = timestamp;
				    (*mp_detectorId1)[eventPos] = d1;
				    (*mp_doi1)[eventPos] = doi1;
				    (*mp_detectorId2)[eventPos] = d2;
				    (*mp_doi2)[eventPos] = doi2;
				    if (hasTOF)
				    {
					    (*mp_tof_ps)[eventPos] =
					        *(reinterpret_cast<float*>(&(buffPtr[bufferPos])));
					    bufferPos += sizeof(float);
				    }
				    if (hasRandoms)
				    {
					    (*mp_randoms)[eventPos] =
					        *(reinterpret_cast<float*>(&(buffPtr[bufferPos])));
					    // Uncomment this if we add another field:
					    // bufferPos += sizeof(float);
				    }
			    }
			    else
			    {
				    throw std::invalid_argument(
				        "Detectors invalid in list-mode event " +
				        std::to_string(eventPos));
			    }
		    });
		eventStart += numEventsBatchCurr;
	}
}

void ListModeLUTDOIOwned::readFromFileBound(const std::string& listMode_fname,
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
	int numFieldsPerEvent = 3;  // Excluding DOI
	if (hasTOF)
	{
		numFieldsPerEvent++;
	}
	if (hasRandoms)
	{
		numFieldsPerEvent++;
	}

	size_t sizeOfAnEvent_bytes =
	    numFieldsPerEvent * sizeof(float) + 2 * sizeof(unsigned char);
	if (fileSize_bytes <= 0 || (fileSize_bytes % sizeOfAnEvent_bytes) != 0)
	{
		throw std::runtime_error("Error: Input file has incorrect size in "
		                         "ListModeLUTOwned::readFromFileBound.");
	}

	size_t totalNumEvents = fileSize_bytes / sizeOfAnEvent_bytes;
	ASSERT_MSG(totalNumEvents > 0, "The number of events seems to be zero...");
	static_assert(sizeof(unsigned char) == 1);

	// Gather last event and first event to know the scan duration
	auto eventBuffer = std::make_unique<unsigned char[]>(sizeOfAnEvent_bytes);
	static_assert(sizeof(timestamp_t) == sizeof(uint32_t));

	fin.read(reinterpret_cast<char*>(eventBuffer.get()), sizeOfAnEvent_bytes);
	timestamp_t firstTimestamp =
	    reinterpret_cast<timestamp_t*>(eventBuffer.get())[0];

	fin.seekg(-static_cast<std::streamoff>(sizeOfAnEvent_bytes), std::ios::end);
	fin.read(reinterpret_cast<char*>(eventBuffer.get()), sizeOfAnEvent_bytes);
	timestamp_t lastTimestamp =
	    reinterpret_cast<timestamp_t*>(eventBuffer.get())[0];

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
	std::vector<uint32_t> detector1s;
	std::vector<unsigned char> doi1s;
	std::vector<uint32_t> detector2s;
	std::vector<unsigned char> doi2s;
	std::vector<float> tofValues;
	std::vector<float> randomsValues;

	timestamps.reserve(reservedSize);
	detector1s.reserve(reservedSize);
	detector2s.reserve(reservedSize);
	if (hasTOF)
	{
		tofValues.reserve(reservedSize);
	}
	if (hasRandoms)
	{
		randomsValues.reserve(reservedSize);
	}

	fin.seekg(0, std::ios::beg);

	size_t bufferSize_bytes = 1ull << 30;
	bufferSize_bytes = std::min(fileSize_bytes, bufferSize_bytes);
	auto buff = std::make_unique<unsigned char[]>(bufferSize_bytes);
	unsigned char* buffPtr = buff.get();

	size_t posStart_event = 0;
	while (posStart_event < totalNumEvents)
	{
		size_t readSize_bytes =
		    std::min(bufferSize_bytes,
		             sizeOfAnEvent_bytes * (totalNumEvents - posStart_event));
		const size_t readSize_events = readSize_bytes / sizeOfAnEvent_bytes;

		// Make sure the read size is a multiple of the size of one event
		readSize_bytes = readSize_events * sizeOfAnEvent_bytes;

		fin.read(reinterpret_cast<char*>(buffPtr), readSize_bytes);

		for (size_t i = 0; i < readSize_events; i++)
		{
			const size_t eventPos = posStart_event + i;
			size_t bufferPos = sizeOfAnEvent_bytes * i;

			const timestamp_t timestamp =
			    *reinterpret_cast<timestamp_t*>(&(buffPtr[bufferPos]));
			bufferPos += sizeof(timestamp_t);

			const det_id_t d1 =
			    *(reinterpret_cast<det_id_t*>(&(buffPtr[bufferPos])));
			bufferPos += sizeof(det_id_t);

			const unsigned char doi1 = buffPtr[bufferPos];
			bufferPos += sizeof(unsigned char);

			const det_id_t d2 =
			    *(reinterpret_cast<det_id_t*>(&(buffPtr[bufferPos])));
			bufferPos += sizeof(det_id_t);

			const unsigned char doi2 = buffPtr[bufferPos];
			bufferPos += sizeof(unsigned char);

			if (CHECK_LIKELY(d1 < numDets && d2 < numDets))
			{
				timestamps.push_back(timestamp);
				detector1s.push_back(d1);
				detector2s.push_back(d2);
				doi1s.push_back(doi1);
				doi2s.push_back(doi2);
				if (hasTOF)
				{
					tofValues.push_back(
					    *(reinterpret_cast<float*>(&(buffPtr[bufferPos]))));
					bufferPos += sizeof(float);
				}
				if (hasRandoms)
				{
					randomsValues.push_back(
					    *(reinterpret_cast<float*>(&(buffPtr[bufferPos]))));
					// Uncomment this if we add another field:
					// bufferPos += sizeof(float);
				}
			}
			else
			{
				throw std::invalid_argument(
				    "Detectors invalid in list-mode event " +
				    std::to_string(eventPos));
			}
		}
		posStart_event += readSize_bytes / sizeOfAnEvent_bytes;
	}

	size_t numEvents = timestamps.size();


	ASSERT_MSG(numEvents > 0, "The number of events seems to be zero...");
	allocate(numEvents);

	std::memcpy(mp_timestamps->getRawPointer(), timestamps.data(),
	            numEvents * sizeof(timestamp_t));
	std::memcpy(mp_detectorId1->getRawPointer(), detector1s.data(),
	            numEvents * sizeof(det_id_t));
	std::memcpy(mp_doi1->getRawPointer(), doi1s.data(),
	            numEvents * sizeof(unsigned char));
	std::memcpy(mp_detectorId2->getRawPointer(), detector2s.data(),
	            numEvents * sizeof(det_id_t));
	std::memcpy(mp_doi2->getRawPointer(), doi2s.data(),
	            numEvents * sizeof(unsigned char));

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

bool ListModeLUTDOI::hasArbitraryLORs() const
{
	return true;
}

Line3D ListModeLUTDOI::getArbitraryLOR(bin_t id) const
{
	const det_id_t detId1 = getDetector1(id);
	const det_id_t detId2 = getDetector2(id);
	const Vector3D p1 = mr_scanner.getDetectorPos(detId1);
	const Vector3D p2 = mr_scanner.getDetectorPos(detId2);
	const Vector3D n1 = mr_scanner.getDetectorOrient(detId1);
	const Vector3D n2 = mr_scanner.getDetectorOrient(detId2);
	const float layerSize = (1 << 8) / static_cast<float>(m_numLayers);
	const float doi1_t = std::floor((*mp_doi1)[id] / layerSize) *
	                     mr_scanner.crystalDepth /
	                     static_cast<float>(m_numLayers);
	const float doi2_t = std::floor((*mp_doi2)[id] / layerSize) *
	                     mr_scanner.crystalDepth /
	                     static_cast<float>(m_numLayers);
	const Vector3D p1_doi{
	    p1.x + (doi1_t - 0.5f * mr_scanner.crystalDepth) * n1.x,
	    p1.y + (doi1_t - 0.5f * mr_scanner.crystalDepth) * n1.y,
	    p1.z + (doi1_t - 0.5f * mr_scanner.crystalDepth) * n1.z};
	const Vector3D p2_doi{
	    p2.x + (doi2_t - 0.5f * mr_scanner.crystalDepth) * n2.x,
	    p2.y + (doi2_t - 0.5f * mr_scanner.crystalDepth) * n2.y,
	    p2.z + (doi2_t - 0.5f * mr_scanner.crystalDepth) * n2.z};
	return Line3D{{p1_doi.x, p1_doi.y, p1_doi.z},
	              {p2_doi.x, p2_doi.y, p2_doi.z}};
}

void ListModeLUTDOI::writeToFile(const std::string& listMode_fname) const
{
	const bool hasTOF = mp_tof_ps != nullptr;
	const bool hasRandoms = mp_randoms != nullptr;

	int numFields = 3;  // Number of 4-byte fields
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
	const size_t sizeOfAnEvent =
	    numFields * sizeof(float) + (2 * sizeof(unsigned char));

	constexpr size_t numEventsBatch = 1ull << 15;
	auto buff =
	    std::make_unique<unsigned char[]>(numEventsBatch * sizeOfAnEvent);
	size_t eventStart = 0;
	while (eventStart < numEvents)
	{
		const size_t numEventsBatchCurr =
		    std::min(numEventsBatch, numEvents - eventStart);
		const size_t writeSize = numEventsBatchCurr * sizeOfAnEvent;
		for (size_t i = 0; i < numEventsBatchCurr; i++)
		{
			size_t bufferPos = sizeOfAnEvent * i;
			const size_t arrayPos = eventStart + i;

			memcpy(&buff[bufferPos], &(*mp_timestamps)[arrayPos],
			       sizeof(timestamp_t));
			bufferPos += sizeof(timestamp_t);

			memcpy(&buff[bufferPos], &(*mp_detectorId1)[arrayPos],
			       sizeof(det_id_t));
			bufferPos += sizeof(det_id_t);

			buff[bufferPos] = (*mp_doi1)[arrayPos];
			bufferPos += sizeof(unsigned char);

			memcpy(&buff[bufferPos], &(*mp_detectorId2)[arrayPos],
			       sizeof(det_id_t));
			bufferPos += sizeof(det_id_t);

			buff[bufferPos] = (*mp_doi2)[arrayPos];
			bufferPos += sizeof(unsigned char);

			if (hasTOF)
			{
				memcpy(&buff[bufferPos], &(*mp_tof_ps)[arrayPos],
				       sizeof(float));
				bufferPos += sizeof(float);
			}

			if (hasRandoms)
			{
				memcpy(&buff[bufferPos], &(*mp_randoms)[arrayPos],
				       sizeof(float));
				// Uncomment this if we add another field:
				// bufferPos += sizeof(float);
			}
		}
		file.write(reinterpret_cast<char*>(buff.get()), writeSize);
		eventStart += numEventsBatchCurr;
	}
	file.close();
}

void ListModeLUTDOIOwned::allocate(size_t num_events)
{
	static_cast<Array1DOwned<timestamp_t>*>(mp_timestamps.get())
	    ->allocate(num_events);
	static_cast<Array1DOwned<det_id_t>*>(mp_detectorId1.get())
	    ->allocate(num_events);
	static_cast<Array1DOwned<det_id_t>*>(mp_detectorId2.get())
	    ->allocate(num_events);
	static_cast<Array1DOwned<unsigned char>*>(mp_doi1.get())
	    ->allocate(num_events);
	static_cast<Array1DOwned<unsigned char>*>(mp_doi2.get())
	    ->allocate(num_events);
	if (hasTOF())
	{
		static_cast<Array1DOwned<float>*>(mp_tof_ps.get())
		    ->allocate(num_events);
	}
	if (hasRandomsEstimates())
	{
		static_cast<Array1DOwned<float>*>(mp_randoms.get())
		    ->allocate(num_events);
	}
}

void ListModeLUTDOIAlias::bind(const Array1DBase<timestamp_t>* pp_timestamps,
                               const Array1DBase<det_id_t>* pp_detector_ids1,
                               const Array1DBase<det_id_t>* pp_detector_ids2,
                               const Array1DBase<unsigned char>* pp_doi1,
                               const Array1DBase<unsigned char>* pp_doi2,
                               const Array1DBase<float>* pp_tof_ps,
                               const Array1DBase<float>* pp_randoms)
{
	static_cast<Array1DAlias<timestamp_t>*>(mp_timestamps.get())
	    ->bind(*pp_timestamps);
	if (mp_timestamps->getRawPointer() == nullptr)
	{
		throw std::runtime_error("The timestamps array could not be bound");
	}

	static_cast<Array1DAlias<det_id_t>*>(mp_detectorId1.get())
	    ->bind(*pp_detector_ids1);
	if (mp_detectorId1->getRawPointer() == nullptr)
	{
		throw std::runtime_error("The detector_ids1 array could not be bound");
	}

	static_cast<Array1DAlias<det_id_t>*>(mp_detectorId2.get())
	    ->bind(*pp_detector_ids2);
	if (mp_detectorId2->getRawPointer() == nullptr)
	{
		throw std::runtime_error("The detector_ids2 array could not be bound");
	}

	static_cast<Array1DAlias<unsigned char>*>(mp_doi1.get())->bind(*pp_doi1);
	if (mp_doi1->getRawPointer() == nullptr)
	{
		throw std::runtime_error("The doi1 array could not be bound");
	}
	static_cast<Array1DAlias<unsigned char>*>(mp_doi2.get())->bind(*pp_doi2);
	if (mp_doi2->getRawPointer() == nullptr)
	{
		throw std::runtime_error("The doi2 array could not be bound");
	}

	if (mp_tof_ps != nullptr)
	{
		ASSERT_MSG(
		    pp_tof_ps != nullptr,
		    "TOF is enabled for the list-mode but no TOF array was provided");
		static_cast<Array1DAlias<float>*>(mp_tof_ps.get())->bind(*pp_tof_ps);
		if (mp_tof_ps->getRawPointer() == nullptr)
			throw std::runtime_error("The tof_ps array could not be bound");
	}

	if (mp_randoms != nullptr)
	{
		ASSERT_MSG(pp_randoms != nullptr,
		           "Randoms are enabled for the list-mode but no Randoms "
		           "estimates array was provided");
		static_cast<Array1DAlias<float>*>(mp_randoms.get())->bind(*pp_randoms);
		if (mp_randoms->getRawPointer() == nullptr)
			throw std::runtime_error("The randoms array could not be bound");
	}
}

std::unique_ptr<ProjectionData>
    ListModeLUTDOIOwned::create(const Scanner& scanner,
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

	const auto numLayersVariant = options.at("num_layers");
	int numLayers = ListModeLUTDOIOwned::DefaultNumLayers;

	if (!std::holds_alternative<std::monostate>(numLayersVariant))
	{
		ASSERT(std::holds_alternative<int>(numLayersVariant));
		numLayers = std::get<int>(numLayersVariant);
	}

	std::unique_ptr<ListModeLUTDOIOwned> lm;
	lm = std::make_unique<ListModeLUTDOIOwned>(scanner, filename, flagTOF,
	                                           flagRandoms, numLayers);

	return lm;
}

plugin::OptionsListPerPlugin ListModeLUTDOIOwned::getOptions()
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
	     {"Flag for reading randoms estimates column",
	      io::TypeOfArgument::BOOL}},
	    {"num_layers", {"Number of layers", io::TypeOfArgument::INT}}};
}


REGISTER_PROJDATA_PLUGIN("LM-DOI", ListModeLUTDOIOwned,
                         ListModeLUTDOIOwned::create,
                         ListModeLUTDOIOwned::getOptions)

}  // namespace yrt
