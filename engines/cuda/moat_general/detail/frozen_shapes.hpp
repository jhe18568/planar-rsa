#pragma once

#include "binary_reader.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// ============================================================================
// Independent Frozen Shape Whitelist & FLINT Arb Geometry/Area Proofs
// ============================================================================

struct FrozenPiece { double x, y, r, start; };
struct Capsule { V2<double> a, b; double r; };
struct Arc { double x, y, r, lo, hi; };

constexpr double FROZEN_FINAL_ANGLE = 0x1.921fb54442d18p+2;

static constexpr FrozenPiece DISK_PIECES[5] = {
    {0.0, 0.0, 0x1.20dd750429b6dp-1, 0.0},
    {0.0, 0.0, 0x1.20dd750429b6dp-1, 0x1.41b2f769cf0e0p+0},
    {0.0, 0.0, 0x1.20dd750429b6dp-1, 0x1.41b2f769cf0e0p+1},
    {0.0, 0.0, 0x1.20dd750429b6dp-1, 0x1.e28c731eb6950p+1},
    {0.0, 0.0, 0x1.20dd750429b6dp-1, 0x1.41b2f769cf0e0p+2},
};

static constexpr FrozenPiece CKK_PIECES[7] = {
    {0x1.fc9b4fbc9132ap-3, -0x1.601ba5d0b60edp-2, 0x1.fc9b4fbc9132ap-3, 0.0},
    {0x1.cc103cc9cdd53p-57, 0x1.19b1280e27a61p-1, 0x1.fc9b4fbc9132ap-3, 0x1.15731754a1821p-2},
    {0x1.cc103cc9cdd53p-57, 0x1.19b1280e27a61p-1, 0x1.fc9b4fbc9132ap-3, 0x1.921fb54442d18p+0},
    {-0x1.fc9b4fbc9132ap-3, -0x1.601ba5d0b60edp-2, 0x1.fc9b4fbc9132ap-3, 0x1.6f715259aea14p+1},
    {-0x1.fc9b4fbc9132ap-3, -0x1.601ba5d0b60edp-2, 0x1.fc9b4fbc9132ap-3, 0x1.e5507120096dcp+1},
    {0x1.fc9b4fbc9132ap-3, -0x1.601ba5d0b60edp-2, 0x1.fc9b4fbc9132ap-3, 0x1.2d97c7f3321d2p+2},
    {0x1.fc9b4fbc9132ap-3, -0x1.601ba5d0b60edp-2, 0x1.fc9b4fbc9132ap-3, 0x1.5fdbbe9bba775p+2},
};

static constexpr FrozenPiece VC8_PIECES[10] = {
    {0x1.cbe924d335668p-3, -0x1.5e2f24811aa73p-2, 0x1.07fa6d903d25ap-2, 0.0},
    {-0x1.684bb3b65112ep+3, -0x1.857f6337498aap+1, 0x1.81c2312541165p+3, 0x1.d916872b020c2p-3},
    {-0x1.139249f234082p-4, 0x1.1be5d286d00b3p-1, 0x1.3236f9f93cb0cp-2, 0x1.3e76c8b439581p-2},
    {0x1.07fa6d903d25ap-54, 0x1.63350ff0baf87p-1, 0x1.27a7d6defcce0p-3, 0x1.1eec82110f9e5p+0},
    {0x1.139249f234088p-4, 0x1.1be5d286d00b3p-1, 0x1.3236f9f93cb0cp-2, 0x1.02a9743bbb026p+1},
    {0x1.684bb3b65112fp+3, -0x1.857f6337498acp+1, 0x1.81c2312541165p+3, 0x1.6a50dc2dbba68p+1},
    {-0x1.cbe924d33566ap-3, -0x1.5e2f24811aa84p-2, 0x1.07fa6d903d25ap-2, 0x1.748e4cd192b0cp+1},
    {-0x1.cbe924d33566ap-3, -0x1.5e2f24811aa84p-2, 0x1.07fa6d903d25ap-2, 0x1.d9ca737ab3c77p+1},
    {0x1.49f908f44c6f0p-51, 0x1.53132051e8c33p-1, 0x1.496d671b5c17bp+0, 0x1.1f834d11ea6f1p+2},
    {0x1.cbe924d335668p-3, -0x1.5e2f24811aa73p-2, 0x1.07fa6d903d25ap-2, 0x1.3bac42d479cb3p+2},
};

static constexpr FrozenPiece F6_KS_PIECES[25] = {
    {-0x1.eab73a775b2d2p+0, -0x1.80ba45f8fce13p-3, 0x1.31237f6d36ecbp+1, 0x0p+0},
    {0x1.af56eb3ff11e4p-3, -0x1.50cc4840459d7p-3, 0x1.0671ddc32598p-2, 0x1.6872b020c49ep-7},
    {-0x1.ade72f834f52fp+2, -0x1.cb3b2d1a7607ap+0, 0x1.d7e23d1924f0bp+2, 0x1.d916872b020c5p-3},
    {0x1.1b10d81f22747p-5, 0x1.816448c01ce25p-2, 0x1.1fecc411be5ebp-2, 0x1.3e76c8b439581p-2},
    {-0x1.ce77dff9598fbp+0, -0x1.68df7ac8641f4p-1, 0x1.3547780d2fc03p+1, 0x1.0fdf3b645a1cbp-1},
    {-0x1.058930268980ep-4, 0x1.0810061a72fe8p-1, 0x1.2791a2c2ec33ep-2, 0x1.38d4fdf3b645ap-1},
    {-0x1.6ec2067324a6bp-5, 0x1.128cafa9dcfd4p-1, 0x1.0ae75faa80546p-2, 0x1.a43f6a8885a3p-1},
    {-0x1.12276f88e3913p-8, 0x1.3d918c2e30e83p-1, 0x1.56b5000786d6ap-3, 0x1.1eec82110f9e5p+0},
    {0x1.082c80a017a83p-54, 0x1.4bbd7a6dde559p-1, 0x1.1d6079d6af17bp-3, 0x1.6bb94edddc6b2p+0},
    {0x1.12276f88e39d8p-8, 0x1.3d918c2e30e84p-1, 0x1.56b5000786d6ap-3, 0x1.b8861baaa937fp+0},
    {0x1.6ec2067324a83p-5, 0x1.128cafa9dcfd5p-1, 0x1.0ae75faa80546p-2, 0x1.02a9743bbb026p+1},
    {0x1.0589302689816p-4, 0x1.0810061a72fe8p-1, 0x1.2791a2c2ec33ep-2, 0x1.290fdaa22168cp+1},
    {0x1.ce77dff9598fdp+0, -0x1.68df7ac8641f2p-1, 0x1.3547780d2fc03p+1, 0x1.43ea75c755402p+1},
    {-0x1.1b10d81f2274ep-5, 0x1.816448c01ce23p-2, 0x1.1fecc411be5ebp-2, 0x1.4e27e66b2c4a6p+1},
    {0x1.ade72f834f52fp+2, -0x1.cb3b2d1a7607dp+0, 0x1.d7e23d1924f0bp+2, 0x1.6a50dc2dbba68p+1},
    {-0x1.af56eb3ff11dep-3, -0x1.50cc4840459f9p-3, 0x1.0671ddc32598p-2, 0x1.748e4cd192b0cp+1},
    {0x1.eab73a775b2d1p+0, -0x1.80ba45f8fce27p-3, 0x1.31237f6d36ecbp+1, 0x1.90b74294220cep+1},
    {-0x1.b47c7e5ba8c8ap-3, -0x1.5719742e6ee16p-2, 0x1.fd99fe23ef85ap-3, 0x1.9af4b337f9172p+1},
    {-0x1.edf0ea0b209edp-4, -0x1.6333e3fd06dd6p-3, 0x1.bd81a90ad7ec2p-2, 0x1.0c5019deb73bep+2},
    {0x1.e7afa121624bep-7, 0x1.bac3426c72b83p-2, 0x1.0e4c4d3cc61d8p+0, 0x1.1f834d11ea6f1p+2},
    {0x1.082c80a017a83p-54, 0x1.f9557a071658p-3, 0x1.bd3e457d1c265p-1, 0x1.28790fa14698p+2},
    {-0x1.e7afa1216247bp-7, 0x1.bac3426c72b85p-2, 0x1.0e4c4d3cc61d8p+0, 0x1.32b680451da24p+2},
    {0x1.edf0ea0b209e9p-4, -0x1.6333e3fd06ddap-3, 0x1.bd81a90ad7ec2p-2, 0x1.3bac42d479cb3p+2},
    {0x1.b47c7e5ba8c84p-3, -0x1.5719742e6ee1ap-2, 0x1.fd99fe23ef85ap-3, 0x1.4edf7607acfe6p+2},
    {-0x1.eab73a775b2d2p+0, -0x1.80ba45f8fce13p-3, 0x1.31237f6d36ecbp+1, 0x1.8db5364a67aebp+2},
};

static constexpr FrozenPiece F6_KC_PIECES[25] = {
    {-0x1.cc99042779df4p-2, -0x1.00573a4a4f48ap-2, 0x1.ebc8feecf1273p-1, 0x0p+0},
    {0x1.09947102528cfp-2, -0x1.f0b475570c247p-3, 0x1.0159494d0709ep-2, 0x1.6872b020c49ep-7},
    {-0x1.f2dc86e947831p+1, -0x1.385df11c56509p+0, 0x1.215f741fc865p+2, 0x1.d916872b020c5p-3},
    {0x1.3ad0dbafc000ep-3, 0x1.4fb01a9f4d60ep-4, 0x1.10a306af62b44p-2, 0x1.3e76c8b439581p-2},
    {-0x1.57a5c62e3ffa7p+2, -0x1.94afb6895b813p+1, 0x1.aaf8ffbb6a19cp+2, 0x1.0fdf3b645a1cbp-1},
    {-0x1.21c98ea16818cp-3, 0x1.000fa88317543p-1, 0x1.2791a2c2ec33ep-2, 0x1.38d4fdf3b645ap-1},
    {-0x1.14c2dc79e9911p-3, 0x1.038e8bb2e553dp-1, 0x1.1e038c6572e96p-2, 0x1.a43f6a8885a3p-1},
    {-0x1.c5c6980003dfp-4, 0x1.1d5e43357e14p-1, 0x1.c95e0c693654bp-3, 0x1.1eec82110f9e5p+0},
    {-0x1.925f331659328p-4, 0x1.47e20df4865cp-1, 0x1.1d6079d6af17bp-3, 0x1.6bb94edddc6b2p+0},
    {-0x1.8ca90b6e29cap-4, 0x1.4328be89f7379p-1, 0x1.307ca691a1acbp-3, 0x1.b8861baaa937fp+0},
    {-0x1.28e9ea7a5a86fp-4, 0x1.295907075e776p-1, 0x1.a325b2f3512abp-3, 0x1.02a9743bbb026p+1},
    {-0x1.f38b1d9ba7f7p-7, 0x1.09e30a59207b1p-1, 0x1.2791a2c2ec33ep-2, 0x1.290fdaa22168cp+1},
    {0x1.219c06d8dcafdp-1, 0x1.cc99a5c170ep-4, 0x1.fee52ba7e3bc2p-1, 0x1.43ea75c755402p+1},
    {-0x1.89992f8afbd05p-5, 0x1.e43228e0a8981p-2, 0x1.25055887dcecdp-2, 0x1.4e27e66b2c4a6p+1},
    {0x1.003197f30bc9ep+2, -0x1.a898d11c42014p-1, 0x1.22a5993d50088p+2, 0x1.6a50dc2dbba68p+1},
    {-0x1.3abe5237a40ecp-3, 0x1.2fd7cf1a9e5a9p-3, 0x1.15bb9b2581426p-2, 0x1.748e4cd192b0cp+1},
    {0x1.8ea39f55c5dc1p+2, 0x1.401babe0f1243p-4, 0x1.a9db9f41936aap+2, 0x1.90b74294220cep+1},
    {-0x1.4a2f0b8acb0fp-3, -0x1.742e089d95079p-2, 0x1.fd99fe23ef85ap-3, 0x1.9af4b337f9172p+1},
    {-0x1.0b03086e183bep-3, -0x1.3d0387e2f1369p-2, 0x1.3e5e8d0f97d0ap-2, 0x1.0c5019deb73bep+2},
    {-0x1.922a4a4c6b0bep-5, 0x1.b9a322e9e09fbp-5, 0x1.5de3f080ac11ap-1, 0x1.1f834d11ea6f1p+2},
    {-0x1.bace42648891dp-5, -0x1.0523ae0cce04bp-7, 0x1.3e1b2981dc0abp-1, 0x1.28790fa14698p+2},
    {-0x1.9448fd9ec9245p-4, 0x1.19103965281a6p-1, 0x1.2e15143b96246p+0, 0x1.32b680451da24p+2},
    {-0x1.1d6047a338cc5p-6, 0x1.7bd10d1445d47p-3, 0x1.9d757e7e4c1f7p-1, 0x1.3bac42d479cb3p+2},
    {0x1.0a700986f128cp-2, -0x1.329600059f6e5p-2, 0x1.fd99fe23ef85ap-3, 0x1.4edf7607acfe6p+2},
    {-0x1.cc99042779df4p-2, -0x1.00573a4a4f48ap-2, 0x1.ebc8feecf1273p-1, 0x1.8db5364a67aebp+2},
};

static constexpr FrozenPiece F6_KCM_PIECES[25] = {
    {-0x1.8ea39f55c5dcp+2, 0x1.401babe0f123ep-4, 0x1.a9db9f41936a9p+2, 0x0p+0},
    {0x1.3abe5237a40e9p-3, 0x1.2fd7cf1a9e5a6p-3, 0x1.15bb9b2581425p-2, 0x1.6872b020c4ap-7},
    {-0x1.003197f30bc9dp+2, -0x1.a898d11c42013p-1, 0x1.22a5993d50087p+2, 0x1.d916872b020cp-3},
    {0x1.89992f8afbcfbp-5, 0x1.e43228e0a897ep-2, 0x1.25055887dceccp-2, 0x1.3e76c8b43958p-2},
    {-0x1.219c06d8dcafdp-1, 0x1.cc99a5c170dfbp-4, 0x1.fee52ba7e3bcp-1, 0x1.0fdf3b645a1c8p-1},
    {0x1.f38b1d9ba7f4cp-7, 0x1.09e30a59207bp-1, 0x1.2791a2c2ec33dp-2, 0x1.38d4fdf3b6458p-1},
    {0x1.28e9ea7a5a86ap-4, 0x1.295907075e775p-1, 0x1.a325b2f3512aap-3, 0x1.a43f6a8885a3p-1},
    {0x1.8ca90b6e29c9bp-4, 0x1.4328be89f7377p-1, 0x1.307ca691a1acap-3, 0x1.1eec82110f9e4p+0},
    {0x1.925f331659323p-4, 0x1.47e20df4865bep-1, 0x1.1d6079d6af17ap-3, 0x1.6bb94edddc6b1p+0},
    {0x1.c5c6980003deap-4, 0x1.1d5e43357e13fp-1, 0x1.c95e0c6936549p-3, 0x1.b8861baaa937ep+0},
    {0x1.14c2dc79e990ep-3, 0x1.038e8bb2e553cp-1, 0x1.1e038c6572e95p-2, 0x1.02a9743bbb026p+1},
    {0x1.21c98ea168189p-3, 0x1.000fa88317542p-1, 0x1.2791a2c2ec33dp-2, 0x1.290fdaa22168cp+1},
    {0x1.57a5c62e3ffa5p+2, -0x1.94afb6895b812p+1, 0x1.aaf8ffbb6a19bp+2, 0x1.43ea75c755402p+1},
    {-0x1.3ad0dbafc000fp-3, 0x1.4fb01a9f4d609p-4, 0x1.10a306af62b43p-2, 0x1.4e27e66b2c4a5p+1},
    {0x1.f2dc86e94782fp+1, -0x1.385df11c56508p+0, 0x1.215f741fc864fp+2, 0x1.6a50dc2dbba68p+1},
    {-0x1.09947102528cfp-2, -0x1.f0b475570c247p-3, 0x1.0159494d0709dp-2, 0x1.748e4cd192b0cp+1},
    {0x1.cc99042779df1p-2, -0x1.00573a4a4f48ap-2, 0x1.ebc8feecf1271p-1, 0x1.90b74294220cep+1},
    {-0x1.0a700986f128cp-2, -0x1.329600059f6e5p-2, 0x1.fd99fe23ef858p-3, 0x1.9af4b337f9172p+1},
    {0x1.1d6047a338cb2p-6, 0x1.7bd10d1445d43p-3, 0x1.9d757e7e4c1f6p-1, 0x1.0c5019deb73bep+2},
    {0x1.9448fd9ec924p-4, 0x1.19103965281a5p-1, 0x1.2e15143b96245p+0, 0x1.1f834d11ea6f1p+2},
    {0x1.bace426488913p-5, -0x1.0523ae0cce062p-7, 0x1.3e1b2981dc0aap-1, 0x1.28790fa14698p+2},
    {0x1.922a4a4c6b0b4p-5, 0x1.b9a322e9e09f4p-5, 0x1.5de3f080ac118p-1, 0x1.32b680451da24p+2},
    {0x1.0b03086e183bbp-3, -0x1.3d0387e2f1369p-2, 0x1.3e5e8d0f97d09p-2, 0x1.3bac42d479cb3p+2},
    {0x1.4a2f0b8acb0ecp-3, -0x1.742e089d95078p-2, 0x1.fd99fe23ef858p-3, 0x1.4edf7607acfe6p+2},
    {-0x1.8ea39f55c5dcp+2, 0x1.401babe0f123ep-4, 0x1.a9db9f41936a9p+2, 0x1.8db5364a67aebp+2},
};

static constexpr double Q1000_RADIUS = 0x1.79bdbd9c8e5e5p-3;
static constexpr Capsule Q1000_CAPSULES[36] = {
    {{0x1.da298aa9479c6p-2, 0x1.79bdbd9c8e5e6p-2}, {0x1.a5ee33c6bd5b3p-2, 0x1.a6a36af2bc31fp-2}, Q1000_RADIUS},
    {{0x1.a5ee33c6bd5b3p-2, 0x1.a6a36af2bc31fp-2}, {0x1.6c4e81000a378p-2, 0x1.cc5dd1d2899b6p-2}, Q1000_RADIUS},
    {{0x1.6c4e81000a378p-2, 0x1.cc5dd1d2899b6p-2}, {0x1.2e44ac791af03p-2, 0x1.ea491d59cb8d3p-2}, Q1000_RADIUS},
    {{0x1.2e44ac791af03p-2, 0x1.ea491d59cb8d3p-2}, {0x1.d9bc37b21e780p-3, 0x1.ffe3619ee8fadp-2}, Q1000_RADIUS},
    {{0x1.d9bc37b21e780p-3, 0x1.ffe3619ee8fadp-2}, {0x1.526d9ce822008p-3, 0x1.066767eec2ebdp-1}, Q1000_RADIUS},
    {{0x1.a5ee33c6bd5b0p-2, -0x1.a6a36af2bc31fp-2}, {0x1.da298aa9479c4p-2, -0x1.79bdbd9c8e5e5p-2}, Q1000_RADIUS},
    {{0x1.6c4e81000a373p-2, -0x1.cc5dd1d2899b7p-2}, {0x1.a5ee33c6bd5b0p-2, -0x1.a6a36af2bc31fp-2}, Q1000_RADIUS},
    {{0x1.2e44ac791af04p-2, -0x1.ea491d59cb8d0p-2}, {0x1.6c4e81000a373p-2, -0x1.cc5dd1d2899b7p-2}, Q1000_RADIUS},
    {{0x1.d9bc37b21e780p-3, -0x1.ffe3619ee8faap-2}, {0x1.2e44ac791af04p-2, -0x1.ea491d59cb8d0p-2}, Q1000_RADIUS},
    {{0x1.526d9ce821ff4p-3, -0x1.066767eec2ebbp-1}, {0x1.d9bc37b21e780p-3, -0x1.ffe3619ee8faap-2}, Q1000_RADIUS},
    {{0x1.526d9ce822008p-3, 0x1.066767eec2ebdp-1}, {0x1.91d2303a5fb7dp-4, 0x1.0869a6e86a690p-1}, Q1000_RADIUS},
    {{0x1.91d2303a5fb7dp-4, 0x1.0869a6e86a690p-1}, {0x1.fc1e92556f3cap-6, 0x1.05efb4a954d55p-1}, Q1000_RADIUS},
    {{0x1.fc1e92556f3cap-6, 0x1.05efb4a954d55p-1}, {-0x1.1db64d13adbf6p-5, 0x1.fe08a41d63d76p-2}, Q1000_RADIUS},
    {{-0x1.1db64d13adbf6p-5, 0x1.fe08a41d63d76p-2}, {-0x1.93423b9086921p-4, 0x1.e78b1667b8d17p-2}, Q1000_RADIUS},
    {{-0x1.93423b9086921p-4, 0x1.e78b1667b8d17p-2}, {-0x1.44e16989ae849p-3, 0x1.c8c869efe9aa0p-2}, Q1000_RADIUS},
    {{0x1.91d2303a5fb74p-4, -0x1.0869a6e86a68ep-1}, {0x1.526d9ce821ff4p-3, -0x1.066767eec2ebbp-1}, Q1000_RADIUS},
    {{0x1.fc1e92556f383p-6, -0x1.05efb4a954d53p-1}, {0x1.91d2303a5fb74p-4, -0x1.0869a6e86a68ep-1}, Q1000_RADIUS},
    {{-0x1.1db64d13adc28p-5, -0x1.fe08a41d63d70p-2}, {0x1.fc1e92556f383p-6, -0x1.05efb4a954d53p-1}, Q1000_RADIUS},
    {{-0x1.93423b9086939p-4, -0x1.e78b1667b8d11p-2}, {-0x1.1db64d13adc28p-5, -0x1.fe08a41d63d70p-2}, Q1000_RADIUS},
    {{-0x1.44e16989ae85cp-3, -0x1.c8c869efe9a97p-2}, {-0x1.93423b9086939p-4, -0x1.e78b1667b8d11p-2}, Q1000_RADIUS},
    {{-0x1.44e16989ae849p-3, 0x1.c8c869efe9aa0p-2}, {-0x1.b71741107cc5dp-3, 0x1.a24631e392aa2p-2}, Q1000_RADIUS},
    {{-0x1.b71741107cc5dp-3, 0x1.a24631e392aa2p-2}, {-0x1.0f29589dd4deap-2, 0x1.74aba6d5ae33ap-2}, Q1000_RADIUS},
    {{-0x1.0f29589dd4deap-2, 0x1.74aba6d5ae33ap-2}, {-0x1.3c69b970d9a69p-2, 0x1.40bed09991798p-2}, Q1000_RADIUS},
    {{-0x1.3c69b970d9a69p-2, 0x1.40bed09991798p-2}, {-0x1.628842b6d06e8p-2, 0x1.07612a541d7e1p-2}, Q1000_RADIUS},
    {{-0x1.628842b6d06e8p-2, 0x1.07612a541d7e1p-2}, {-0x1.80df6cba1b126p-2, 0x1.93179eb2abdf1p-3}, Q1000_RADIUS},
    {{-0x1.b71741107cc60p-3, -0x1.a24631e392a9dp-2}, {-0x1.44e16989ae85cp-3, -0x1.c8c869efe9a97p-2}, Q1000_RADIUS},
    {{-0x1.0f29589dd4deap-2, -0x1.74aba6d5ae336p-2}, {-0x1.b71741107cc60p-3, -0x1.a24631e392a9dp-2}, Q1000_RADIUS},
    {{-0x1.3c69b970d9a6ep-2, -0x1.40bed09991790p-2}, {-0x1.0f29589dd4deap-2, -0x1.74aba6d5ae336p-2}, Q1000_RADIUS},
    {{-0x1.628842b6d06e9p-2, -0x1.07612a541d7dbp-2}, {-0x1.3c69b970d9a6ep-2, -0x1.40bed09991790p-2}, Q1000_RADIUS},
    {{-0x1.80df6cba1b126p-2, -0x1.93179eb2abde8p-3}, {-0x1.628842b6d06e9p-2, -0x1.07612a541d7dbp-2}, Q1000_RADIUS},
    {{-0x1.80df6cba1b126p-2, 0x1.93179eb2abdf1p-3}, {-0x1.96eb77274e30bp-2, 0x1.109682e45e515p-3}, Q1000_RADIUS},
    {{-0x1.96eb77274e30bp-2, 0x1.109682e45e515p-3}, {-0x1.a44ca52be8e7dp-2, 0x1.12eb6b8f949bdp-4}, Q1000_RADIUS},
    {{-0x1.a44ca52be8e7dp-2, 0x1.12eb6b8f949bdp-4}, {-0x1.a8c8dd320c653p-2, 0x1.36e29b24423b5p-53}, Q1000_RADIUS},
    {{-0x1.a8c8dd320c653p-2, 0x1.36e29b24423b5p-53}, {-0x1.a44ca52be8e7fp-2, -0x1.12eb6b8f94999p-4}, Q1000_RADIUS},
    {{-0x1.a44ca52be8e7fp-2, -0x1.12eb6b8f94999p-4}, {-0x1.96eb77274e30bp-2, -0x1.109682e45e50dp-3}, Q1000_RADIUS},
    {{-0x1.96eb77274e30bp-2, -0x1.109682e45e50dp-3}, {-0x1.80df6cba1b126p-2, -0x1.93179eb2abde8p-3}, Q1000_RADIUS},
};

static constexpr double Q1005_RADIUS = 0x1.79ecb9b18798ap-3;
static constexpr Capsule Q1005_CAPSULES[36] = {
    {{0x1.a5adda4c7f761p-2, -0x1.a79c1fe21d61bp-2}, {0x1.d9fda19e56393p-2, -0x1.7ade98e0b1897p-2}, Q1005_RADIUS},
    {{0x1.6c0078b94e562p-2, -0x1.cd2e281d0142dp-2}, {0x1.a5adda4c7f761p-2, -0x1.a79c1fe21d61bp-2}, Q1005_RADIUS},
    {{0x1.2def6711f0f62p-2, -0x1.eaf1e6c7222c1p-2}, {0x1.6c0078b94e562p-2, -0x1.cd2e281d0142dp-2}, Q1005_RADIUS},
    {{0x1.d90f28df801bap-3, -0x1.003331d174669p-1}, {0x1.2def6711f0f62p-2, -0x1.eaf1e6c7222c1p-2}, Q1005_RADIUS},
    {{0x1.51c8cf1d95651p-3, -0x1.069753e921351p-1}, {0x1.d90f28df801bap-3, -0x1.003331d174669p-1}, Q1005_RADIUS},
    {{0x1.d9fda19e56399p-2, 0x1.7ade98e0b188ep-2}, {0x1.a5adda4c7f767p-2, 0x1.a79c1fe21d613p-2}, Q1005_RADIUS},
    {{0x1.a5adda4c7f767p-2, 0x1.a79c1fe21d613p-2}, {0x1.6c0078b94e568p-2, 0x1.cd2e281d01428p-2}, Q1005_RADIUS},
    {{0x1.6c0078b94e568p-2, 0x1.cd2e281d01428p-2}, {0x1.2def6711f0f71p-2, 0x1.eaf1e6c7222b8p-2}, Q1005_RADIUS},
    {{0x1.2def6711f0f71p-2, 0x1.eaf1e6c7222b8p-2}, {0x1.d90f28df801c1p-3, 0x1.003331d174667p-1}, Q1005_RADIUS},
    {{0x1.d90f28df801c1p-3, 0x1.003331d174667p-1}, {0x1.51c8cf1d95657p-3, 0x1.069753e921350p-1}, Q1005_RADIUS},
    {{0x1.90abcb5257924p-4, -0x1.0889a85362196p-1}, {0x1.51c8cf1d95651p-3, -0x1.069753e921351p-1}, Q1005_RADIUS},
    {{0x1.f84fe6fda766cp-6, -0x1.0601bfced7884p-1}, {0x1.90abcb5257924p-4, -0x1.0889a85362196p-1}, Q1005_RADIUS},
    {{-0x1.1f200f8320e50p-5, -0x1.fe152377fa901p-2}, {0x1.f84fe6fda766cp-6, -0x1.0601bfced7884p-1}, Q1005_RADIUS},
    {{-0x1.93afdfde7bc72p-4, -0x1.e7849931afe73p-2}, {-0x1.1f200f8320e50p-5, -0x1.fe152377fa901p-2}, Q1005_RADIUS},
    {{-0x1.44f2388fb5601p-3, -0x1.c8b3a6745cbdap-2}, {-0x1.93afdfde7bc72p-4, -0x1.e7849931afe73p-2}, Q1005_RADIUS},
    {{0x1.51c8cf1d95657p-3, 0x1.069753e921350p-1}, {0x1.90abcb525794fp-4, 0x1.0889a85362194p-1}, Q1005_RADIUS},
    {{0x1.90abcb525794fp-4, 0x1.0889a85362194p-1}, {0x1.f84fe6fda768cp-6, 0x1.0601bfced7883p-1}, Q1005_RADIUS},
    {{0x1.f84fe6fda768cp-6, 0x1.0601bfced7883p-1}, {-0x1.1f200f8320e41p-5, 0x1.fe152377fa8ffp-2}, Q1005_RADIUS},
    {{-0x1.1f200f8320e41p-5, 0x1.fe152377fa8ffp-2}, {-0x1.93afdfde7bc69p-4, 0x1.e7849931afe70p-2}, Q1005_RADIUS},
    {{-0x1.93afdfde7bc69p-4, 0x1.e7849931afe70p-2}, {-0x1.44f2388fb55f5p-3, 0x1.c8b3a6745cbdap-2}, Q1005_RADIUS},
    {{-0x1.b70176d6400a5p-3, -0x1.a227d1f1ebcf4p-2}, {-0x1.44f2388fb5601p-3, -0x1.c8b3a6745cbdap-2}, Q1005_RADIUS},
    {{-0x1.0f0bb97009855p-2, -0x1.748820d389468p-2}, {-0x1.b70176d6400a5p-3, -0x1.a227d1f1ebcf4p-2}, Q1005_RADIUS},
    {{-0x1.3c3ac0a227856p-2, -0x1.409a43077eba2p-2}, {-0x1.0f0bb97009855p-2, -0x1.748820d389468p-2}, Q1005_RADIUS},
    {{-0x1.624a093ecfb5cp-2, -0x1.073f3aadca38cp-2}, {-0x1.3c3ac0a227856p-2, -0x1.409a43077eba2p-2}, Q1005_RADIUS},
    {{-0x1.8094a9c549eafp-2, -0x1.92df1a45f03e5p-3}, {-0x1.624a093ecfb5cp-2, -0x1.073f3aadca38cp-2}, Q1005_RADIUS},
    {{-0x1.44f2388fb55f5p-3, 0x1.c8b3a6745cbdap-2}, {-0x1.b70176d640099p-3, 0x1.a227d1f1ebcf6p-2}, Q1005_RADIUS},
    {{-0x1.b70176d640099p-3, 0x1.a227d1f1ebcf6p-2}, {-0x1.0f0bb97009854p-2, 0x1.748820d389466p-2}, Q1005_RADIUS},
    {{-0x1.0f0bb97009854p-2, 0x1.748820d389466p-2}, {-0x1.3c3ac0a227856p-2, 0x1.409a43077eba2p-2}, Q1005_RADIUS},
    {{-0x1.3c3ac0a227856p-2, 0x1.409a43077eba2p-2}, {-0x1.624a093ecfb5cp-2, 0x1.073f3aadca38ap-2}, Q1005_RADIUS},
    {{-0x1.624a093ecfb5cp-2, 0x1.073f3aadca38ap-2}, {-0x1.8094a9c549eacp-2, 0x1.92df1a45f03ebp-3}, Q1005_RADIUS},
    {{-0x1.969761869f9b2p-2, -0x1.106e1c53739d2p-3}, {-0x1.8094a9c549eafp-2, -0x1.92df1a45f03e5p-3}, Q1005_RADIUS},
    {{-0x1.a3f2d15cde980p-2, -0x1.12c15db494108p-4}, {-0x1.969761869f9b2p-2, -0x1.106e1c53739d2p-3}, Q1005_RADIUS},
    {{-0x1.a86d18e9923efp-2, -0x1.68a97c30333f3p-55}, {-0x1.a3f2d15cde980p-2, -0x1.12c15db494108p-4}, Q1005_RADIUS},
    {{-0x1.a3f2d15cde980p-2, 0x1.12c15db494103p-4}, {-0x1.a86d18e9923efp-2, -0x1.68a97c30333f3p-55}, Q1005_RADIUS},
    {{-0x1.969761869f9b3p-2, 0x1.106e1c53739c7p-3}, {-0x1.a3f2d15cde980p-2, 0x1.12c15db494103p-4}, Q1005_RADIUS},
    {{-0x1.8094a9c549eacp-2, 0x1.92df1a45f03ebp-3}, {-0x1.969761869f9b3p-2, 0x1.106e1c53739c7p-3}, Q1005_RADIUS},
};

struct VerifiedShape {
    std::string name;
    bool is_disk = false;
    int  charts  = 2;
    std::vector<Arc> arcs;
    std::vector<Capsule> capsules;
    double r_max_arb = 0.0;
    double r_in_arb  = 0.0;
    double area_lo_arb = 0.0;
    double area_hi_arb = 0.0;
    // Engine-reported certified meta (checked to enclose Arb bounds!)
    double meta_area_lo = 0.0;
    double meta_area_hi = 0.0;
    double meta_r_max   = 0.0;
    double meta_r_in    = 0.0;
};

V2<B> unit_b(const B& ang) {
    V2<B> u;
    arb_sin_cos(u.y.v, u.x.v, ang.v, g_prec);
    return u;
}

bool outside_cone_b(const V2<B>& a, const V2<B>& b, const V2<B>& dir) {
    return arb_is_negative(cross(a, dir).v) || arb_is_negative(cross(dir, b).v);
}

// Verify frozen Shape2D record (26400 bytes) + ShapeCertMeta against whitelist & prove
// r_max, r_in, asymmetry, and actual area enclosure [area_lo_arb, area_hi_arb] in 128-bit Arb!
VerifiedShape verify_frozen_shape(Bytes shape_bytes, Bytes meta_bytes) {
    require(shape_bytes.size() == 26400, "unexpected Shape2D byte size");
    require(meta_bytes.size() >= 32, "meta record too small");

    // Extract Shape2D::name at byte offset 104 (64 bytes)
    std::string name;
    for (size_t i = 0; i < 64 && shape_bytes[104 + i] != 0; ++i) {
        name.push_back(static_cast<char>(shape_bytes[104 + i]));
    }

    VerifiedShape s{};
    s.name = name;
    s.meta_area_lo = f64at(meta_bytes, 0);
    s.meta_area_hi = f64at(meta_bytes, 8);
    s.meta_r_max   = f64at(meta_bytes, 16);
    s.meta_r_in    = f64at(meta_bytes, 24);

    std::span<const FrozenPiece> pieces;
    std::span<const Capsule> ring;
    if (name == "disk") { pieces = DISK_PIECES; s.is_disk = true; s.charts = 1; }
    else if (name == "ckk_hw140_r025") { pieces = CKK_PIECES; s.charts = 2; }
    else if (name == "vc8_apex_ogive_c28_s58") { pieces = VC8_PIECES; s.charts = 2; }
    else if (name == "f6_ks_w25_e30") { pieces = F6_KS_PIECES; s.charts = 2; }
    else if (name == "f6_kc_w25_e30") { pieces = F6_KC_PIECES; s.charts = 2; }
    else if (name == "f6_kc_mirror_w25_e30") { pieces = F6_KCM_PIECES; s.charts = 2; }
    else if (name == "c_ring:2.8:1.000:36") { ring = Q1000_CAPSULES; s.charts = 2; }
    else if (name == "c_ring:2.8:1.005:36") { ring = Q1005_CAPSULES; s.charts = 2; }
    else {
        throw std::runtime_error("shape not in cold-verifier frozen whitelist: " + name);
    }

    auto check_f64 = [&](size_t off, double expected) {
        require(std::bit_cast<uint64_t>(f64at(shape_bytes, off)) == std::bit_cast<uint64_t>(expected),
                "frozen geometry bit mismatch at Shape2D offset " + std::to_string(off));
    };

    g_prec = 128;
    if (!ring.empty()) {
        require(shape_bytes[0] == 1 && shape_bytes[1] == 0 && shape_bytes[2] == 1 &&
                shape_bytes[3] == 0 && u32at(shape_bytes, 8) == 0 && u32at(shape_bytes, 12) == 36,
                "invalid 36-capsule PrimitiveUnion header / is_centered_disk");
        double rmax_hi = 0.0;
        for (size_t i = 0; i < 36; ++i) {
            require(shape_bytes[3264 + i] == 1, "expected Capsule primitive");
            const Capsule& c = ring[i];
            check_f64(11744 + 8 * i, c.a.x);
            check_f64(13024 + 8 * i, c.a.y);
            check_f64(14304 + 8 * i, c.b.x);
            check_f64(15584 + 8 * i, c.b.y);
            check_f64(4064  + 8 * i, c.r);

            const V2<B> pa{B(c.a.x), B(c.a.y)}, pb{B(c.b.x), B(c.b.y)};
            const B r(c.r), len = sqrt_b(norm2(pb - pa));
            require(r > B(0) && len > B(0), "degenerate ring capsule");
            rmax_hi = std::max({rmax_hi, arb_directed(sqrt_b(norm2(pa)) + r, true),
                                arb_directed(sqrt_b(norm2(pb)) + r, true)});
            // Prove origin strictly outside every capsule -> r_in = 0!
            require(sqrt_b(norm2(pa)) > len + r, "failed to prove C-ring central opening (r_in=0)");
        }
        s.capsules.assign(ring.begin(), ring.end());
        s.r_max_arb = rmax_hi;
        s.r_in_arb  = 0.0;

        // 100% EXACT Analytic Per-Joint Voronoi-Wedge Area Proof for 36-Capsule C-Ring in 128-bit Arb!
        // Zero average-turn-angle heuristic and zero eps_vtx perturbation approximation!
        auto pt_bit_eq = [](V2<double> p, V2<double> q) {
            return std::bit_cast<uint64_t>(p.x) == std::bit_cast<uint64_t>(q.x) &&
                   std::bit_cast<uint64_t>(p.y) == std::bit_cast<uint64_t>(q.y);
        };
        const double r0_d = s.capsules[0].r;
        for (const auto& c : s.capsules) {
            require(std::bit_cast<uint64_t>(c.r) == std::bit_cast<uint64_t>(r0_d),
                    "C-ring capsules do not share identical exact radius");
        }
        // Build bit-exact contiguous polyline v_0, v_1, ..., v_36
        std::vector<V2<double>> verts;
        std::vector<bool> used(36, false);
        int start_seg = -1; bool flip_start = false;
        for (int i = 0; i < 36; ++i) {
            int deg_a = 0, deg_b = 0;
            for (int j = 0; j < 36; ++j) {
                if (i == j) continue;
                if (pt_bit_eq(s.capsules[i].a, s.capsules[j].a) || pt_bit_eq(s.capsules[i].a, s.capsules[j].b)) ++deg_a;
                if (pt_bit_eq(s.capsules[i].b, s.capsules[j].a) || pt_bit_eq(s.capsules[i].b, s.capsules[j].b)) ++deg_b;
            }
            if (deg_a == 0 && s.capsules[i].a.y > 0.0) { start_seg = i; flip_start = false; break; }
            if (deg_b == 0 && s.capsules[i].b.y > 0.0) { start_seg = i; flip_start = true; break; }
        }
        require(start_seg >= 0, "could not find bit-exact C-ring start endpoint");
        used[start_seg] = true;
        verts.push_back(flip_start ? s.capsules[start_seg].b : s.capsules[start_seg].a);
        verts.push_back(flip_start ? s.capsules[start_seg].a : s.capsules[start_seg].b);
        for (int step = 1; step < 36; ++step) {
            int nxt = -1; bool flip = false;
            for (int j = 0; j < 36; ++j) {
                if (used[j]) continue;
                if (pt_bit_eq(verts.back(), s.capsules[j].a)) { nxt = j; flip = false; break; }
                if (pt_bit_eq(verts.back(), s.capsules[j].b)) { nxt = j; flip = true; break; }
            }
            require(nxt >= 0, "C-ring polyline not bit-exact contiguous");
            used[nxt] = true;
            verts.push_back(flip ? s.capsules[nxt].a : s.capsules[nxt].b);
        }

        // Convert to 128-bit Arb vertices, edges, lengths, inward unit normals, and exact 35 turning angles!
        const B r_cap(r0_d);
        std::vector<V2<B>> V(37);
        for (size_t k = 0; k < 37; ++k) V[k] = {B(verts[k].x), B(verts[k].y)};
        std::vector<V2<B>> E(36), uE(36), nIn(36);
        std::vector<B> L(36);
        for (size_t k = 0; k < 36; ++k) {
            E[k] = V[k + 1] - V[k];
            L[k] = norm_b(E[k]);
            require(L[k] > B(0), "degenerate C-ring segment");
            uE[k]  = {E[k].x / L[k], E[k].y / L[k]};
            nIn[k] = {-uE[k].y, uE[k].x}; // CCW inward unit normal
        }
        // Check strictly CCW convex turns alpha_k in (0, pi/2) at all 35 interior vertices
        std::vector<B> alphas(35), w_bis(37);
        w_bis[0] = B(0);
        w_bis[36] = B(0);
        B sum_alpha(0);
        const B half_pi = pi_b() * B(0.5);
        for (size_t k = 1; k < 36; ++k) {
            const B cr = cross(E[k - 1], E[k]);
            const B dt = dot(E[k - 1], E[k]);
            B a; arb_atan2(a.v, cr.v, dt.v, g_prec);
            require(a > B(0) && a < half_pi, "C-ring interior turn angle not strictly in (0, pi/2)");
            alphas[k - 1] = a;
            sum_alpha = sum_alpha + a;
            B half_a = a * B(0.5), tan_ha;
            arb_tan(tan_ha.v, half_a.v, g_prec);
            w_bis[k] = r_cap * tan_ha;
        }
        require(sum_alpha < B(2) * pi_b(), "C-ring total turning angle >= 2*pi");
        // Certify non-overlapping inner Voronoi bisectors along EVERY segment: w_k + w_{k+1} < L_k
        for (size_t k = 0; k < 36; ++k) {
            require(w_bis[k] + w_bis[k + 1] < L[k], "C-ring inner Voronoi bisectors overlap on segment");
        }
        // Certify strict inner polar convexity around circumcenter O_c of (V[0], V[18], V[36]):
        //   Every inner offset vertex q_k = V[k] + r*(n_{k-1}+n_k)/(1 + n_{k-1}.n_k) lies strictly
        //   outside O_c on its positive side, with strictly CCW polar advance & total polar span < 2*pi!
        const B ax = V[0].x, ay = V[0].y, bx = V[18].x, by = V[18].y, cx = V[36].x, cy = V[36].y;
        const B D = B(2) * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
        const B a2 = ax*ax + ay*ay, b2 = bx*bx + by*by, c2 = cx*cx + cy*cy;
        const V2<B> Oc{(a2*(by - cy) + b2*(cy - ay) + c2*(ay - by)) / D,
                       (a2*(cx - bx) + b2*(ax - cx) + c2*(bx - ax)) / D};
        std::vector<V2<B>> Q_in(37);
        Q_in[0]  = V[0]  + V2<B>{r_cap * nIn[0].x,  r_cap * nIn[0].y};
        Q_in[36] = V[36] + V2<B>{r_cap * nIn[35].x, r_cap * nIn[35].y};
        for (size_t k = 1; k < 36; ++k) {
            const B denom = B(1) + dot(nIn[k - 1], nIn[k]);
            require(denom > B(0), "C-ring inner offset denominator <= 0");
            const B scale = r_cap / denom;
            Q_in[k] = V[k] + V2<B>{scale * (nIn[k - 1].x + nIn[k].x), scale * (nIn[k - 1].y + nIn[k].y)};
        }
        B sum_polar(0);
        for (size_t k = 0; k < 36; ++k) {
            // O_c must lie strictly on the inward side of inner offset edge [Q_in[k], Q_in[k+1]]
            require(dot(Oc - Q_in[k], nIn[k]) > B(0), "C-ring inner offset edge fails convexity around Oc");
            const B p_cr = cross(Q_in[k] - Oc, Q_in[k + 1] - Oc);
            const B p_dt = dot(Q_in[k] - Oc, Q_in[k + 1] - Oc);
            B dphi; arb_atan2(dphi.v, p_cr.v, p_dt.v, g_prec);
            require(dphi > B(0), "C-ring inner offset polyline not strictly CCW around Oc");
            sum_polar = sum_polar + dphi;
        }
        require(sum_polar < B(2) * pi_b(), "C-ring inner polar span >= 2*pi");

        // Certify end-cap non-overlap & strict continuum containment on BOTH ends (v_0 and v_36):
        //   Let H_end = {z : (z - v_end) . e_end <= 0} be the outward half-plane at end v_end,
        //   and D_end = B_r(v_end) cap H_end the end semicircle of the Voronoi tube decomposition.
        //   For every non-end segment S_j (j != skip_seg), we certify in 128-bit Arb EITHER:
        //     (a) dist(v_end, S_j) > 2*r (line 680): then B_r(S_j) cap B_r(v_end) = empty, so
        //         B_r(S_j) is strictly disjoint from the end semicircle D_end; OR
        //     (b) both endpoints of S_j lie strictly in {(z - v_end) . e_end > 0} AND
        //         dist(c_+/-, S_j) >= r for both end-chord corners c_+/- = v_end +/- r*n_end,
        //         proving every ball B_r(y) (y in S_j) that crosses partial H_end satisfies
        //         B_r(y) cap H_end subseteq D_end!
        require(norm_b(V[36] - V[0]) > B(2) * r_cap, "C-ring end caps overlap");
        auto pt_seg_dist2_ge = [](const V2<B>& p, const V2<B>& sa, const V2<B>& sb, const B& thresh2) -> bool {
            const V2<B> e = sb - sa;
            const B ee = norm2(e);
            const B da = norm2(p - sa), db = norm2(p - sb);
            const B pa = dot(p - sa, e);
            if (pa <= B(0)) return da >= thresh2;
            const B pb = dot(p - sb, e);
            if (pb >= B(0)) return db >= thresh2;
            const B cr = cross(e, p - sa);
            return (cr * cr >= thresh2 * ee) && (da >= thresh2) && (db >= thresh2);
        };
        const B r2 = r_cap * r_cap;
        const B two_r2 = B(4) * r2;
        for (int end_idx = 0; end_idx < 2; ++end_idx) {
            const V2<B> vend = (end_idx == 0) ? V[0] : V[36];
            const V2<B> eend = (end_idx == 0) ? uE[0] : (-uE[35]);
            const V2<B> nend = (end_idx == 0) ? nIn[0] : nIn[35];
            const V2<B> c_plus  = vend + V2<B>{r_cap * nend.x, r_cap * nend.y};
            const V2<B> c_minus = vend - V2<B>{r_cap * nend.x, r_cap * nend.y};
            const size_t skip_seg = (end_idx == 0) ? 0 : 35;
            for (size_t j = 0; j < 36; ++j) {
                if (j == skip_seg) continue;
                // Either whole segment S_j is > 2r from vend, OR both endpoints lie strictly in +eend
                // half-plane AND whole segment S_j is at distance >= r from BOTH c_plus and c_minus!
                if (pt_seg_dist2_ge(vend, V[j], V[j + 1], two_r2)) continue;
                require(dot(V[j] - vend, eend) > B(0) && dot(V[j + 1] - vend, eend) > B(0),
                        "C-ring non-end segment intrudes into end-cap half-plane within 2r");
                require(pt_seg_dist2_ge(c_plus,  V[j], V[j + 1], r2) &&
                        pt_seg_dist2_ge(c_minus, V[j], V[j + 1], r2),
                        "C-ring non-end segment capsule protrudes outside end semicircle");
            }
        }

        // Exact analytic area of the pairwise-interior-disjoint Voronoi decomposition!
        B exact_area = pi_b() * r2;
        for (size_t k = 0; k < 36; ++k) {
            exact_area = exact_area + B(2) * r_cap * L[k];
        }
        for (size_t k = 0; k < 35; ++k) {
            B half_a = alphas[k] * B(0.5), tan_ha;
            arb_tan(tan_ha.v, half_a.v, g_prec);
            exact_area = exact_area + r2 * (half_a - tan_ha);
        }
        s.area_lo_arb = arb_directed(exact_area, false);
        s.area_hi_arb = arb_directed(exact_area, true);
    } else {
        const uint8_t exp_disk_byte = s.is_disk ? 1u : 0u;
        require(shape_bytes[0] == 0 && shape_bytes[1] == 0 && shape_bytes[2] == 0 &&
                shape_bytes[3] == exp_disk_byte && u32at(shape_bytes, 8) == pieces.size() &&
                u32at(shape_bytes, 12) == 0,
                "invalid ArcSpline header / is_centered_disk / arc count");
        for (size_t i = 0; i < pieces.size(); ++i) {
            const auto& p = pieces[i];
            check_f64(168 + 8 * i, p.x);
            check_f64(168 + 8 * (64 + i), p.y);
            check_f64(168 + 8 * (128 + i), p.r);
            check_f64(168 + 8 * (192 + i), p.start);
            const double end = (i + 1 == pieces.size()) ? FROZEN_FINAL_ANGLE : pieces[i + 1].start;
            s.arcs.push_back({p.x, p.y, p.r, p.start, end});
        }
        check_f64(168 + 8 * (192 + pieces.size()), FROZEN_FINAL_ANGLE);

        if (s.is_disk) {
            const double rad = pieces[0].r;
            for (const auto& p : pieces) require(p.x == 0 && p.y == 0 && p.r == rad, "disk not centered");
            const B r(rad);
            const B a = pi_b() * r * r;
            s.r_max_arb = rad;
            s.r_in_arb  = rad;
            s.area_lo_arb = arb_directed(a, false);
            s.area_hi_arb = arb_directed(a, true);
        } else {
            // Independently prove r_max, r_in, and exact area enclosure in 128-bit Arb!
            const B turn = B(2) * pi_b();
            double rmax_hi = 0.0, rin_lo = 1e300;
            B area_inner(0), perim_b(0), max_junc_err(0);
            for (size_t i = 0; i < s.arcs.size(); ++i) {
                const auto& ar = s.arcs[i];
                const auto& nx = s.arcs[(i + 1) % s.arcs.size()];
                const bool last = (i + 1 == s.arcs.size());
                const V2<B> c{B(ar.x), B(ar.y)}, nc{B(nx.x), B(nx.y)};
                const B R(ar.r), nR(nx.r);
                const B a0(ar.lo), a1 = last ? turn : B(ar.hi);
                const V2<B> u0 = unit_b(a0);
                const V2<B> u1 = last ? V2<B>{B(1), B(0)} : unit_b(a1);
                const V2<B> nu0 = unit_b(B(nx.lo));

                const V2<B> p0 = c + V2<B>{R * u0.x, R * u0.y};
                const V2<B> p1 = c + V2<B>{R * u1.x, R * u1.y};
                const V2<B> q0 = nc + V2<B>{nR * nu0.x, nR * nu0.y};

                rmax_hi = std::max({rmax_hi, arb_directed(norm_b(p0), true),
                                    arb_directed(norm_b(p1), true)});
                if (!outside_cone_b(u0, u1, c)) {
                    rmax_hi = std::max(rmax_hi, arb_directed(norm_b(c) + R, true));
                }
                const B raw_r = last ? (R - R * (turn - B(ar.hi)) * (turn - B(ar.hi)) * B(0.5)) : R;
                rin_lo = std::min({rin_lo, arb_directed(raw_r + dot(c, u0), false),
                                   arb_directed(raw_r + dot(c, u1), false)});
                if (!outside_cone_b(u0, u1, -c)) {
                    rin_lo = std::min(rin_lo, arb_directed(raw_r - norm_b(c), false));
                }

                const B dt = a1 - a0;
                B sin_dt; arb_sin(sin_dt.v, dt.v, g_prec);
                const B cap = B(0.5) * R * R * (dt - sin_dt);
                area_inner = area_inner + B(0.5) * (cross(p0, p1) + cross(p1, q0)) + cap;

                // Decompose (q0 - p1) into normal u1 & CCW tangent t1 = (-u1.y, u1.x):
                //   ds >= 0 is an exact flat boundary edge of conv(arcs); only |dn| & max(0,-ds) are error!
                const V2<B> dv = q0 - p1;
                const B dn = abs_b(dot(dv, u1));
                const B ds = cross(u1, dv);
                const B neg_ds = max_b(B(0), -ds);
                max_junc_err = max_b(max_junc_err, dn + neg_ds);
                perim_b = perim_b + R * dt + norm_b(dv);
            }
            // O(M^2) independent Arb support-excess bound: max_{i,j} max_{u in sector i} (h_{A_j}(u) - h_{A_i}(u))
            // For j != i and u in sector i, h_{A_j}(u) = max(p0_j . u, p1_j . u)!
            std::vector<V2<B>> arc_p0, arc_p1;
            arc_p0.reserve(s.arcs.size());
            arc_p1.reserve(s.arcs.size());
            for (size_t i = 0; i < s.arcs.size(); ++i) {
                const auto& ai = s.arcs[i];
                const bool last = (i + 1 == s.arcs.size());
                const V2<B> ci{B(ai.x), B(ai.y)};
                const B Ri(ai.r);
                const V2<B> u0 = unit_b(B(ai.lo));
                const V2<B> u1 = last ? V2<B>{B(1), B(0)} : unit_b(B(ai.hi));
                arc_p0.push_back(ci + V2<B>{Ri * u0.x, Ri * u0.y});
                arc_p1.push_back(ci + V2<B>{Ri * u1.x, Ri * u1.y});
            }
            B max_sup_excess(0);
            for (size_t i = 0; i < s.arcs.size(); ++i) {
                const auto& ai = s.arcs[i];
                const bool last = (i + 1 == s.arcs.size());
                const V2<B> ci{B(ai.x), B(ai.y)};
                const B Ri(ai.r);
                const V2<B> u0 = unit_b(B(ai.lo));
                const V2<B> u1 = last ? V2<B>{B(1), B(0)} : unit_b(B(ai.hi));
                auto check_pt = [&](const V2<B>& q) {
                    const V2<B> w = q - ci;
                    B ex = max_b(dot(w, u0) - Ri, dot(w, u1) - Ri);
                    if (!outside_cone_b(u0, u1, w)) {
                        ex = max_b(ex, norm_b(w) - Ri);
                    }
                    max_sup_excess = max_b(max_sup_excess, ex);
                };
                for (size_t j = 0; j < s.arcs.size(); ++j) {
                    if (j == i) continue;
                    check_pt(arc_p0[j]);
                    check_pt(arc_p1[j]);
                }
            }
            const B eps = max_junc_err + max_sup_excess;
            const B pad = perim_b * eps + pi_b() * eps * eps;
            s.r_max_arb   = rmax_hi;
            s.r_in_arb    = rin_lo;
            s.area_lo_arb = arb_directed(area_inner - pad, false);
            s.area_hi_arb = arb_directed(area_inner + pad, true);
        }
    }

    // Verify engine's certified meta encloses FLINT Arb's independent certified bounds!
    require(s.meta_r_max >= s.r_max_arb, "engine meta.r_max_cert < Arb r_max for " + name);
    require(s.meta_r_in  <= s.r_in_arb,  "engine meta.r_in_cert > Arb r_in for " + name);
    require(s.meta_area_lo <= s.area_lo_arb, "engine meta.area_lo > Arb area_lo for " + name);
    require(s.meta_area_hi >= s.area_hi_arb, "engine meta.area_hi < Arb area_hi for " + name);
    return s;
}

} // namespace
