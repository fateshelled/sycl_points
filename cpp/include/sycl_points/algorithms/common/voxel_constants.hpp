#pragma once

#include <cstdint>
#include <limits>

#include "sycl_points/points/types.hpp"

namespace sycl_points {
namespace algorithms {

struct VoxelConstants {
    static constexpr uint64_t invalid_coord = std::numeric_limits<uint64_t>::max();
    static constexpr uint64_t deleted_coord = std::numeric_limits<uint64_t>::max() - 1;
    static constexpr uint8_t coord_bit_size = 21;                       // Bits to represent each voxel coordinate
    static constexpr int64_t coord_bit_mask = (1 << 21) - 1;            // Bit mask
    static constexpr int64_t coord_offset = 1 << (coord_bit_size - 1);  // Coordinate offset to make values positive
};

/// @brief Constants for bit-shifting components of the cartesian coordinate key.
struct CartesianCoordComponent {
    static constexpr uint8_t X = 0;
    static constexpr uint8_t Y = 1;
    static constexpr uint8_t Z = 2;
};

/// @brief Constants for bit-shifting components of the polar coordinate key.
struct PolarCoordComponent {
    static constexpr uint8_t DISTANCE = 0;
    static constexpr uint8_t POLAR = 1;
    static constexpr uint8_t AZIMUTH = 2;
};

namespace filter {
namespace kernel {

/// @brief Mix a 64-bit voxel key (SplitMix64 finalizer) for open-addressing hash tables.
SYCL_EXTERNAL inline uint64_t hash_voxel_key(uint64_t key) {
    key ^= key >> 30;
    key *= 0xbf58476d1ce4e5b9ULL;
    key ^= key >> 27;
    key *= 0x94d049bb133111ebULL;
    key ^= key >> 31;
    return key;
}

/// @brief Quantize a 3D point into 21-bit unsigned voxel coordinates with float-range guard before int64 conversion.
SYCL_EXTERNAL inline bool quantize_voxel_coords(const PointType& point, const float voxel_size_inv, uint64_t& c0,
                                                uint64_t& c1, uint64_t& c2) {
    if (!sycl::isfinite(point.x()) || !sycl::isfinite(point.y()) || !sycl::isfinite(point.z())) {
        return false;
    }

    const float fx = sycl::floor(point.x() * voxel_size_inv);
    const float fy = sycl::floor(point.y() * voxel_size_inv);
    const float fz = sycl::floor(point.z() * voxel_size_inv);

    // Guard before int64_t conversion to avoid undefined behavior on large finite coordinates (e.g. 1e20f).
    constexpr float min_coord_f = static_cast<float>(-VoxelConstants::coord_offset);
    constexpr float max_coord_f = static_cast<float>(VoxelConstants::coord_bit_mask - VoxelConstants::coord_offset);
    if (fx < min_coord_f || fx > max_coord_f ||  //
        fy < min_coord_f || fy > max_coord_f ||  //
        fz < min_coord_f || fz > max_coord_f) {
        return false;
    }

    const auto coord0 = static_cast<int64_t>(fx) + VoxelConstants::coord_offset;
    const auto coord1 = static_cast<int64_t>(fy) + VoxelConstants::coord_offset;
    const auto coord2 = static_cast<int64_t>(fz) + VoxelConstants::coord_offset;

    if (coord0 < 0 || VoxelConstants::coord_bit_mask < coord0 ||  //
        coord1 < 0 || VoxelConstants::coord_bit_mask < coord1 ||  //
        coord2 < 0 || VoxelConstants::coord_bit_mask < coord2) {
        return false;
    }

    c0 = static_cast<uint64_t>(coord0);
    c1 = static_cast<uint64_t>(coord1);
    c2 = static_cast<uint64_t>(coord2);
    return true;
}

SYCL_EXTERNAL inline uint64_t compute_voxel_bit(const PointType& point, const float voxel_size_inv) {
    // Ref: https://github.com/koide3/gtsam_points/blob/master/src/gtsam_points/types/point_cloud_cpu_funcs.cpp
    // function: voxelgrid_sampling
    // MIT License

    uint64_t c0 = 0, c1 = 0, c2 = 0;
    if (!quantize_voxel_coords(point, voxel_size_inv, c0, c1, c2)) {
        return VoxelConstants::invalid_coord;
    }

    // Compute voxel coord bits (0|1bit, z|21bit, y|21bit, x|21bit)
    return ((c0 & VoxelConstants::coord_bit_mask) << (VoxelConstants::coord_bit_size * CartesianCoordComponent::X)) |
           ((c1 & VoxelConstants::coord_bit_mask) << (VoxelConstants::coord_bit_size * CartesianCoordComponent::Y)) |
           ((c2 & VoxelConstants::coord_bit_mask) << (VoxelConstants::coord_bit_size * CartesianCoordComponent::Z));
}

/// @brief Expand the lower 21 bits of an integer so each bit is separated by 2 zero bits.
SYCL_EXTERNAL inline uint64_t expand_bits_21(uint64_t v) {
    v &= 0x1FFFFFULL;
    v = (v | (v << 32)) & 0x001F00000000FFFFULL;
    v = (v | (v << 16)) & 0x001F0000FF0000FFULL;
    v = (v | (v << 8)) & 0x100F00F00F00F00FULL;
    v = (v | (v << 4)) & 0x10C30C30C30C30C3ULL;
    v = (v | (v << 2)) & 0x1249249249249249ULL;
    return v;
}

/// @brief Compute a 63-bit 3D Morton code from 21-bit quantized voxel coordinates.
SYCL_EXTERNAL inline uint64_t morton3D_21bit(uint64_t x, uint64_t y, uint64_t z) {
    return expand_bits_21(x) | (expand_bits_21(y) << 1) | (expand_bits_21(z) << 2);
}

/// @brief Compute a 63-bit 3D Morton voxel key for spatial-locality-preserving sorting.
SYCL_EXTERNAL inline uint64_t compute_voxel_morton_bit(const PointType& point, const float voxel_size_inv) {
    uint64_t c0 = 0, c1 = 0, c2 = 0;
    if (!quantize_voxel_coords(point, voxel_size_inv, c0, c1, c2)) {
        return VoxelConstants::invalid_coord;
    }

    return morton3D_21bit(c0, c1, c2);
}

}  // namespace kernel
}  // namespace filter

}  // namespace algorithms
}  // namespace sycl_points
