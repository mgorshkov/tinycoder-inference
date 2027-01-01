/*
 ⚡ TinyCoder AI

 Copyright (c) 2026-2027 Mikhail Gorshkov (mikhail.gorshkov@gmail.com)

 Permission is hereby granted, free of charge, to any person obtaining a copy
 of this software and associated documentation files (the "Software"), to deal
 in the Software without restriction, including without limitation the rights
 to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 copies of the Software, and to permit persons to whom the Software is
 furnished to do so, subject to the following conditions:

 The above copyright notice and this permission notice shall be included in all
 copies or substantial portions of the Software.

 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 SOFTWARE.
*/

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "MmprojLoader.hpp"

namespace tinycoder::musevision {

    /// Special tokens around an image in the Muse text stream.
    constexpr uint32_t kImageStartToken = 200080;
    constexpr uint32_t kImageEndToken = 200081;
    constexpr uint32_t kVideoStartToken = 200082;
    constexpr uint32_t kVideoEndToken = 200083;
    constexpr uint32_t kVideoFrameSeparator = 200087;

    /// Decode an encoded image (PNG/JPEG/PPM via stb_image) into 8-bit RGB.
    bool decodeImageFile(const std::string &path, std::vector<uint8_t> &rgb,
                         uint32_t &width, uint32_t &height, std::string &err);

    /// Resize (LANCZOS stretch to config.imageSize), normalize, patchify,
    /// merge and tokenize one image. `patches` is [temporal][gridY][gridX][3][py][px];
    /// `tokens` is imageStart + imageTokenId*mergedCount + imageEnd.
    bool preprocessMuseImage(const uint8_t *rgb, uint32_t width, uint32_t height,
                             const MuseVisionConfig &config, std::vector<float> &patches,
                             uint32_t &gridWidth, uint32_t &gridHeight,
                             std::vector<uint32_t> &tokens, std::string &err);

    /// Video: 2 fps (frames at 2 fps), capped at 600 frames, 2-frame groups;
    /// each frame is 2x2 average-pooled before patch/merge; token layout
    /// vid_start(200082) + videoTokenId*N per group separated by vid_frame_separator(200087)
    /// + vid_end(200083); `timestamps` carries the "Time: X.Xs" text per group.
    bool preprocessMuseVideo(const std::vector<std::vector<uint8_t>> &frames, uint32_t width,
                             uint32_t height, const MuseVisionConfig &config,
                             std::vector<float> &patches, uint32_t &gridWidth, uint32_t &gridHeight,
                             std::vector<uint32_t> &tokens, std::vector<std::string> &timestamps,
                             std::string &err);

}// namespace tinycoder::musevision
