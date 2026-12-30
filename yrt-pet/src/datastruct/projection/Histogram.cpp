/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/projection/Histogram.hpp"

namespace yrt
{

Histogram::Histogram(const Scanner& pr_scanner) : ProjectionData{pr_scanner} {}

timestamp_t Histogram::getScanDuration() const
{
	// By default, return 1 seconds since the histograms are usually in "counts"
	//  so no scaling needed.
	return 1000u;
}

}  // namespace yrt
