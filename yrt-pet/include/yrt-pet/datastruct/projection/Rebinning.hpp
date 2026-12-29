/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#pragma once

#include "yrt-pet/datastruct/image/ImageParams.hpp"
#include "yrt-pet/datastruct/projection/Histogram3D.hpp"
#include "yrt-pet/datastruct/scanner/Scanner.hpp"
#include "yrt-pet/utils/JSONUtils.hpp"

#include <memory>
#include <string>
#include <vector>

namespace yrt
{
class DetectorMask;
class Histogram;
class Image;
class ProjectionData;

enum class RebinType
{
	DATA,
	ADDITIVE,
	SENSITIVITY
};

RebinType getRebinType(const std::string& rebinType);
std::string getRebinTypeName(RebinType rebinType);

struct RebinParams
{
	// Largest ring difference kept (-1: maximum ring difference of the scanner)
	int maxRingDiff = -1;
	// Evenly spaced planes between the first and last rings (default), so
	// that a regular image grid can have one slice per plane. If false, the
	// planes are on the rings and halfway between them, which is not evenly
	// spaced when there are gaps between blocks (use with the distance-driven
	// projector)
	bool evenPlanes = true;
};

// Single-slice rebinning (SSRB) of 3D data into a 2.5D scanner.
// The 2.5D scanner has 2N-1 planes (N direct planes and N-1 cross planes) and
// a maximum ring difference of 0. The LOR between (c1, r1) and (c2, r2) is
// moved to the LOR between (c1, p) and (c2, p) of the 2.5D scanner, p being
// the plane closest to the middle of the LOR (p = r1 + r2 when the rings are
// evenly spaced). TOF information is ignored.
class SSRB
{
public:
	SSRB(const Scanner& pr_scanner3D, const RebinParams& pr_params);
	// Use an existing 2.5D scanner
	SSRB(const Scanner& pr_scanner3D, const Scanner& pr_scanner2D,
	     const RebinParams& pr_params);

	static std::unique_ptr<Scanner>
	    createRebinnedScanner(const Scanner& scanner3D, bool evenPlanes = true);

	const Scanner& getScanner3D() const;
	const Scanner& getScanner2D() const;
	const RebinParams& getParams() const;
	int getMaxRingDiff() const;
	size_t getNumPlanes() const;
	float getPlaneZ(coord_t plane) const;
	// Image parameters with one slice per plane, the transaxial grid being
	// taken from "transParams" (requires evenly spaced planes)
	ImageParams getImageParams(const ImageParams& transParams) const;

	// Detector index decomposition (d = c + r * detsPerRing + doi * detsPerDOI)
	void getDetectorCoords(det_id_t det, coord_t& posInRing, coord_t& ring,
	                       coord_t& doi) const;
	det_id_t getRebinnedDetector(coord_t posInRing, coord_t plane,
	                             coord_t doi) const;
	det_pair_t getRebinnedDetPair(det_id_t d1, det_id_t d2,
	                              coord_t plane) const;

	// Returns false if the pair is rejected (ring difference too large, or
	// crystal pair outside the 2.5D histogram, e.g. below its minimum angle
	// difference)
	bool isPairAccepted(det_id_t d1, det_id_t d2) const;
	// Plane closest to the middle of the LOR (r1 + r2 for evenly spaced rings)
	coord_t getPlane(det_id_t d1, det_id_t d2) const;
	// 1 / cos(theta), theta being the angle between the LOR and the
	// transaxial plane
	float getPathLengthFactor(det_id_t d1, det_id_t d2) const;

	// Prompts (list-mode or histogram)
	void rebinData(const ProjectionData& dat, Histogram3D& histoOut,
	               const DetectorMask* pp_detectorMask = nullptr) const;
	// Randoms or scatter estimates (in counts). A histogram without bins
	// (count() == 0, e.g. RandomsHistogram) is read for every LOR of the 3D
	// scanner
	void rebinAdditive(const ProjectionData& dat, Histogram3D& histoOut,
	                   const DetectorMask* pp_detectorMask = nullptr) const;
	// Multiplicative factors: sum of sens * acf / cos(theta) over the LORs
	// of the sensitivity histogram if given (it may not cover every
	// detector pair, e.g. GE), else of the ACF histogram, else of the 3D
	// scanner
	// With an attenuation image, the ACF is computed by a Siddon projection
	// per LOR, or, with precomputeACF, by a forward projection of all the LORs
	// beforehand (on the GPU if useGPU; one float per LOR in memory)
	void rebinSensitivity(Histogram3D& histoOut,
	                      const Histogram* pp_sensitivity = nullptr,
	                      bool invertSensitivity = false,
	                      const Histogram* pp_acf = nullptr,
	                      const Image* pp_attImage = nullptr,
	                      const DetectorMask* pp_detectorMask = nullptr,
	                      bool precomputeACF = false,
	                      bool useGPU = false) const;

	// Scanner JSON with an additional "rebin" block describing the parameters
	void writeRebinnedScanner(const std::string& fname) const;
	json getParamsJSON() const;
	// Throws if the "rebin" block of the file does not match the parameters
	void checkRebinnedScannerFile(const std::string& fname) const;

private:
	void setup();
	std::unique_ptr<DetectorMask>
	    gatherMask(const DetectorMask* pp_detectorMask) const;
	void checkInput(const ProjectionData& dat,
	                const Histogram3D& histoOut) const;
	void rebinAllLORs(const Histogram& his, Histogram3D& histoOut,
	                  const DetectorMask* pp_detectorMask) const;

	const Scanner& mr_scanner3D;
	std::unique_ptr<Scanner> mp_scanner2DOwned;
	const Scanner* mp_scanner2D;
	RebinParams m_params;
	int m_maxRingDiff;
	std::vector<float> m_planeZ;
	std::vector<coord_t> m_planeOfRingPair;
	std::vector<bool> m_crystalPairInHisto;
};

}  // namespace yrt
