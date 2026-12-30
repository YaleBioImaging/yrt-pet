/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */


#include "yrt-pet/datastruct/projection/DynamicFraming.hpp"

#include "yrt-pet/utils/Assert.hpp"

#include <fstream>
#include <iostream>

namespace yrt
{

DynamicFraming::DynamicFraming(size_t numFrames)
{
	ASSERT_MSG(numFrames >= 1, "The number of frames must be greater than 0");
	m_frameTimestamps = std::vector<timestamp_t>(numFrames + 1, 0);
}

DynamicFraming::DynamicFraming(
    const std::vector<timestamp_t>& dynamicFramingVector)
    : m_frameTimestamps(dynamicFramingVector)
{
	ASSERT_MSG(m_frameTimestamps.size() > 1,
	           "Need at least two timestamps to define one frame");
}

DynamicFraming::DynamicFraming(const std::string& fname)
{
	readFromFile(fname);
}

void DynamicFraming::readFromFile(const std::string& fname)
{
	std::ifstream infile(fname);
	ASSERT_MSG(infile.is_open(),
	           ("Error opening file \"" + fname + "\"").c_str());
	std::vector<timestamp_t> dynamicFramingVector;
	timestamp_t timestamp;
	while (infile >> timestamp)
	{
		dynamicFramingVector.push_back(timestamp);
	}
	m_frameTimestamps = dynamicFramingVector;
}

void DynamicFraming::writeToFile(const std::string& fname) const
{
	std::ofstream outfile(fname);
	ASSERT_MSG(outfile.is_open(),
	           ("Error opening file \"" + fname + "\"").c_str());
	for (auto& timestamp : m_frameTimestamps)
	{
		outfile << timestamp << "\n";
	}
}

size_t DynamicFraming::getNumFrames() const
{
	return m_frameTimestamps.size() - 1;
}

timestamp_t DynamicFraming::getDuration(frame_t frame) const
{
	const size_t numFrames = getNumFrames();

	if (frame >= 0 && static_cast<size_t>(frame) < numFrames)
	{
		ASSERT(m_frameTimestamps[frame + 1] > m_frameTimestamps[frame]);
		return m_frameTimestamps[frame + 1] - m_frameTimestamps[frame];
	}
	throw std::runtime_error("Frame index out of range");
}

timestamp_t DynamicFraming::getTotalDuration() const
{
	ASSERT(m_frameTimestamps[getNumFrames()] > m_frameTimestamps[0]);
	return m_frameTimestamps[getNumFrames()] - m_frameTimestamps[0];
}

size_t DynamicFraming::getNumTimestamps() const
{
	return m_frameTimestamps.size();
}

void DynamicFraming::setStartingTimestamp(frame_t frame, timestamp_t timestamp)
{
	m_frameTimestamps[frame] = timestamp;
}

void DynamicFraming::setLastTimestamp(timestamp_t timestamp)
{
	m_frameTimestamps[getNumFrames()] = timestamp;
}

bool DynamicFraming::isValid() const
{
	if (m_frameTimestamps.size() <= 1)
	{
		return false;
	}

	timestamp_t t = m_frameTimestamps[0];

	for (size_t frame_i = 1; frame_i < m_frameTimestamps.size(); frame_i++)
	{
		if (m_frameTimestamps[frame_i] <= t)
		{
			return false;
		}

		t = m_frameTimestamps[frame_i];
	}

	return true;
}

timestamp_t DynamicFraming::getStartingTimestamp(frame_t frame) const
{
	return m_frameTimestamps[frame];
}

timestamp_t DynamicFraming::getStoppingTimestamp(frame_t frame) const
{
	return m_frameTimestamps[frame + 1];
}

timestamp_t DynamicFraming::getLastTimestamp() const
{
	return m_frameTimestamps[getNumFrames()];
}

}  // namespace yrt
