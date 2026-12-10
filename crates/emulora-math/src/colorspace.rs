//! Color space conversion matrices and utilities.
//!
//! All matrices are row-major: output[i] = dot(matrix[i], input).
//! Source: IEC 61966-2-1 (sRGB), ICC profiles, CIE standards.

/// sRGB → CIE XYZ (D65), assuming linear input.
/// Matches Python colour-science 4-digit precision for exact parity.
pub const SRGB_TO_XYZ: [[f32; 3]; 3] = [
    [0.4124, 0.3576, 0.1805],
    [0.2126, 0.7152, 0.0722],
    [0.0193, 0.1192, 0.9505],
];

/// f64 variants for the calibration chain (Python parity).
pub const SRGB_TO_XYZ_F64: [[f64; 3]; 3] = [
    [0.4124, 0.3576, 0.1805],
    [0.2126, 0.7152, 0.0722],
    [0.0193, 0.1192, 0.9505],
];
pub const PROPHOTO_TO_XYZ_F64: [[f64; 3]; 3] = [
    [0.7976749, 0.1351917, 0.0313534],
    [0.2880402, 0.7118741, 0.0000857],
    [0.0000000, 0.0000000, 0.8252100],
];
#[allow(
    clippy::excessive_precision,
    reason = "Preserve the published colour matrix coefficients verbatim."
)]
pub const REC2020_TO_XYZ_F64: [[f64; 3]; 3] = [
    [
        0.63695804830129099,
        0.14461690358620841,
        0.16888097516417205,
    ],
    [
        0.26270021201126692,
        0.67799807151887115,
        0.059301716469861938,
    ],
    [0.0, 0.028072693049087445, 1.0609850577107907],
];
// Bit-exact match with colour-science (Python `repr` decimals
// round-trip to the same f64 bits in Rust's correctly-rounded parser).
pub const ACES_TO_XYZ_F64: [[f64; 3]; 3] = [
    [0.9525523959, 0.0, 9.36786e-05],
    [0.3439664498, 0.7281660966, -0.0721325464],
    [0.0, 0.0, 1.0088251844],
];

/// ACEScg (AP1) → CIE XYZ, derived from the ACES S-2014-004
/// primaries and ACES white xy = (0.32168, 0.33767).
pub const ACESCG_TO_XYZ_F64: [[f64; 3]; 3] = [
    [0.6624541811085054, 0.1340042064564331, 0.1561876870049078],
    [0.27222871678091454, 0.6740817658111484, 0.05368951740793705],
    [
        -0.005574649490394155,
        0.0040607335289828215,
        1.0103391003129971,
    ],
];

/// f64 XYZ → RGB matrices (inverses of the *_TO_XYZ_F64 matrices),
/// matching colour-science exactly. colour-science stores the sRGB
/// matrix at the IEC 61966-2-1 standard 4-decimal precision — using
/// the high-precision inverse here produces ~1e-5 of drift in the
/// scan stage.
pub const XYZ_TO_SRGB_F64: [[f64; 3]; 3] = [
    [3.2406, -1.5372, -0.4986],
    [-0.9689, 1.8758, 0.0415],
    [0.0557, -0.204, 1.057],
];
pub const XYZ_TO_PROPHOTO_F64: [[f64; 3]; 3] = [
    [1.3459433, -0.2556075, -0.0511118],
    [-0.5445989, 1.5081673, 0.0205351],
    [0.0, 0.0, 1.2118128],
];
#[allow(
    clippy::excessive_precision,
    reason = "Preserve the published colour matrix coefficients verbatim."
)]
pub const XYZ_TO_REC2020_F64: [[f64; 3]; 3] = [
    [
        1.7166511879712687,
        -0.35567078377639255,
        -0.25336628137365996,
    ],
    [
        -0.66668435183248886,
        1.6164812366349386,
        0.015768545813911142,
    ],
    [
        0.017639857445310794,
        -0.042770613257808537,
        0.94210312123547413,
    ],
];
pub const XYZ_TO_ACES_F64: [[f64; 3]; 3] = [
    [1.0498110175, 0.0, -9.74845e-05],
    [-0.4959030231, 1.3733130458, 0.0982400361],
    [0.0, 0.0, 0.9912520182],
];

/// CIE XYZ at the ACES white point → ACEScg (AP1).
pub const XYZ_TO_ACESCG_F64: [[f64; 3]; 3] = [
    [1.6410233796943254, -0.3248032941847899, -0.2364246952376122],
    [-0.6636628587229829, 1.615331591657338, 0.01675634768553013],
    [
        0.011721894328375445,
        -0.008284441996237417,
        0.9883948585390215,
    ],
];

// TRA2 in ACES S-2014-004, rounded as published.
#[cfg(test)]
pub(crate) const AP1_TO_AP0_REFERENCE: [[f64; 3]; 3] = [
    [0.6954522414, 0.1406786965, 0.1638690622],
    [0.0447945634, 0.8596711185, 0.0955343182],
    [-0.0055258826, 0.0040252103, 1.0015006723],
];

/// Display P3 (D65), W3C CSS Color 4 §10.2 and sample conversion code.
pub const DISPLAY_P3_TO_XYZ_F64: [[f64; 3]; 3] = [
    [0.4865709486482162, 0.265667693169093, 0.1982172852343625],
    [0.2289745640697488, 0.6917385218365064, 0.079286914093745],
    [0.0, 0.0451133818589026, 1.043944368900976],
];
pub const XYZ_TO_DISPLAY_P3_F64: [[f64; 3]; 3] = [
    [2.493496911941425, -0.931383617919124, -0.402710784450717],
    [-0.829488969561575, 1.762664060318346, 0.023624685841944],
    [0.035845830243784, -0.076172389268041, 0.956884524007687],
];

/// Adobe RGB (1998), Adobe's encoding specification §4.3.5.3, with the
/// higher-precision matrices derived from its D65 chromaticities in CSS Color 4.
pub const ADOBE_RGB_TO_XYZ_F64: [[f64; 3]; 3] = [
    [0.5766690429101305, 0.1855582379065463, 0.1882286462349947],
    [0.2973449752505362, 0.627363566255466, 0.0752914584939979],
    [0.0270313613864123, 0.0706888525358272, 0.9913375368376388],
];
pub const XYZ_TO_ADOBE_RGB_F64: [[f64; 3]; 3] = [
    [2.041587903810746, -0.56500697427886, -0.34473135077833],
    [-0.96924363628088, 1.87596750150772, 0.041555057407176],
    [0.013444280632031, -0.118362392231018, 1.015174994391205],
];

pub const DISPLAY_P3_TO_XYZ: [[f32; 3]; 3] = matrix_f32(DISPLAY_P3_TO_XYZ_F64);
pub const XYZ_TO_DISPLAY_P3: [[f32; 3]; 3] = matrix_f32(XYZ_TO_DISPLAY_P3_F64);
pub const ADOBE_RGB_TO_XYZ: [[f32; 3]; 3] = matrix_f32(ADOBE_RGB_TO_XYZ_F64);
pub const XYZ_TO_ADOBE_RGB: [[f32; 3]; 3] = matrix_f32(XYZ_TO_ADOBE_RGB_F64);
pub const ACESCG_TO_XYZ: [[f32; 3]; 3] = matrix_f32(ACESCG_TO_XYZ_F64);
pub const XYZ_TO_ACESCG: [[f32; 3]; 3] = matrix_f32(XYZ_TO_ACESCG_F64);

const fn matrix_f32(matrix: [[f64; 3]; 3]) -> [[f32; 3]; 3] {
    let mut result = [[0.0; 3]; 3];
    let mut row = 0;
    while row < 3 {
        result[row] = [
            matrix[row][0] as f32,
            matrix[row][1] as f32,
            matrix[row][2] as f32,
        ];
        row += 1;
    }
    result
}

/// The standalone pipeline's supported RGB primaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RgbColorSpace {
    Srgb,
    DisplayP3,
    AdobeRgb,
    ProPhotoRgb,
    Rec2020,
    Aces2065,
    AcesCg,
}

impl RgbColorSpace {
    pub const ALL: [Self; 7] = [
        Self::Srgb,
        Self::DisplayP3,
        Self::AdobeRgb,
        Self::ProPhotoRgb,
        Self::Rec2020,
        Self::Aces2065,
        Self::AcesCg,
    ];

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "sRGB" => Some(Self::Srgb),
            "Display P3" => Some(Self::DisplayP3),
            "Adobe RGB" | "Adobe RGB (1998)" => Some(Self::AdobeRgb),
            "ProPhoto RGB" => Some(Self::ProPhotoRgb),
            "Rec. 2020" | "Rec2020" | "ITU-R BT.2020" => Some(Self::Rec2020),
            "ACES2065-1" => Some(Self::Aces2065),
            "ACEScg" | "AP1" => Some(Self::AcesCg),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Srgb => "sRGB",
            Self::DisplayP3 => "Display P3",
            Self::AdobeRgb => "Adobe RGB",
            Self::ProPhotoRgb => "ProPhoto RGB",
            Self::Rec2020 => "Rec. 2020",
            Self::Aces2065 => "ACES2065-1",
            Self::AcesCg => "ACEScg",
        }
    }

    pub const fn is_linear_working_space(self) -> bool {
        matches!(self, Self::Aces2065 | Self::AcesCg)
    }

    pub const fn transfer(self) -> crate::precision::TransferFunction {
        use crate::precision::TransferFunction as Transfer;
        match self {
            Self::Srgb | Self::DisplayP3 => Transfer::Srgb,
            Self::AdobeRgb => Transfer::AdobeRgb,
            Self::ProPhotoRgb => Transfer::ProPhotoRgb,
            Self::Rec2020 => Transfer::Rec2020,
            Self::Aces2065 | Self::AcesCg => Transfer::Linear,
        }
    }

    pub const fn rgb_to_xyz(self) -> [[f64; 3]; 3] {
        match self {
            Self::Srgb => SRGB_TO_XYZ_F64,
            Self::DisplayP3 => DISPLAY_P3_TO_XYZ_F64,
            Self::AdobeRgb => ADOBE_RGB_TO_XYZ_F64,
            Self::ProPhotoRgb => PROPHOTO_TO_XYZ_F64,
            Self::Rec2020 => REC2020_TO_XYZ_F64,
            Self::Aces2065 => ACES_TO_XYZ_F64,
            Self::AcesCg => ACESCG_TO_XYZ_F64,
        }
    }

    pub const fn xyz_to_rgb(self) -> [[f64; 3]; 3] {
        match self {
            Self::Srgb => XYZ_TO_SRGB_F64,
            Self::DisplayP3 => XYZ_TO_DISPLAY_P3_F64,
            Self::AdobeRgb => XYZ_TO_ADOBE_RGB_F64,
            Self::ProPhotoRgb => XYZ_TO_PROPHOTO_F64,
            Self::Rec2020 => XYZ_TO_REC2020_F64,
            Self::Aces2065 => XYZ_TO_ACES_F64,
            Self::AcesCg => XYZ_TO_ACESCG_F64,
        }
    }

    /// RGB to and from D65-relative XYZ for display or perceptual compression.
    pub fn d65_matrices(self) -> ([[f64; 3]; 3], [[f64; 3]; 3]) {
        let rgb_to_xyz = self.rgb_to_xyz();
        let xyz_to_rgb = self.xyz_to_rgb();
        let native = match self {
            Self::ProPhotoRgb => xy_to_xyz_f64(0.3457, 0.3585),
            Self::Aces2065 | Self::AcesCg => xy_to_xyz_f64(0.32168, 0.33767),
            _ => return (rgb_to_xyz, xyz_to_rgb),
        };
        let d65 = xy_to_xyz_f64(0.3127, 0.329);
        (
            mat3_product_f64(chromatic_adaptation_matrix_f64(native, d65), rgb_to_xyz),
            mat3_product_f64(xyz_to_rgb, chromatic_adaptation_matrix_f64(d65, native)),
        )
    }
}

pub fn mat3_product_f64(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    a.map(|row| std::array::from_fn(|j| row[0] * b[0][j] + row[1] * b[1][j] + row[2] * b[2][j]))
}

/// CIE XYZ (D65) → sRGB linear.
/// Exact inverse of the 4-digit SRGB_TO_XYZ above.
#[allow(
    clippy::excessive_precision,
    reason = "Preserve the published colour matrix coefficients verbatim."
)]
pub const XYZ_TO_SRGB: [[f32; 3]; 3] = [
    [3.2406255, -1.5372080, -0.4986286],
    [-0.9689307, 1.8757561, 0.0415175],
    [0.0557101, -0.2040211, 1.0569959],
];

/// ProPhoto RGB → CIE XYZ (D50).
#[allow(
    clippy::excessive_precision,
    reason = "Preserve the published colour matrix coefficients verbatim."
)]
pub const PROPHOTO_TO_XYZ: [[f32; 3]; 3] = [
    [0.7976749, 0.1351917, 0.0313534],
    [0.2880402, 0.7118741, 0.0000857],
    [0.0000000, 0.0000000, 0.8252100],
];

/// CIE XYZ (D50) → ProPhoto RGB.
pub const XYZ_TO_PROPHOTO: [[f32; 3]; 3] = [
    [1.3459433, -0.2556075, -0.0511118],
    [-0.5445989, 1.5081673, 0.0205351],
    [0.0000000, 0.0000000, 1.2118128],
];

/// Rec. 2020 → CIE XYZ (D65).
#[allow(
    clippy::excessive_precision,
    reason = "Preserve the published colour matrix coefficients verbatim."
)]
pub const REC2020_TO_XYZ: [[f32; 3]; 3] = [
    [0.6369580, 0.1446169, 0.1688810],
    [0.2627002, 0.6779981, 0.0593017],
    [0.0000000, 0.0280727, 1.0609851],
];

/// CIE XYZ (D65) → Rec. 2020.
pub const XYZ_TO_REC2020: [[f32; 3]; 3] = [
    [1.7166512, -0.3556708, -0.2533663],
    [-0.6666844, 1.6164812, 0.0157685],
    [0.0176399, -0.0427706, 0.9421031],
];

/// ACES AP0 (ACES2065-1) → CIE XYZ (D60-ish, ACES white).
pub const ACES_TO_XYZ: [[f32; 3]; 3] = [
    [0.9525524, 0.0000000, 0.0000937],
    [0.3439664, 0.7281661, -0.0721325],
    [0.0000000, 0.0000000, 1.0088252],
];

/// CIE XYZ → ACES AP0.
#[allow(
    clippy::excessive_precision,
    reason = "Preserve the published colour matrix coefficients verbatim."
)]
pub const XYZ_TO_ACES: [[f32; 3]; 3] = [
    [1.0498110, 0.0000000, -0.0000974],
    [-0.4959030, 1.3733131, 0.0982400],
    [0.0000000, 0.0000000, 0.9912520],
];

/// CAT02 forward matrix (XYZ → LMS).
pub const CAT02_FORWARD: [[f32; 3]; 3] = [
    [0.7328, 0.4296, -0.1624],
    [-0.7036, 1.6975, 0.0061],
    [0.0030, 0.0136, 0.9834],
];

/// CAT02 inverse matrix (LMS → XYZ).
pub const CAT02_INVERSE: [[f32; 3]; 3] = [
    [1.096124, -0.278869, 0.182745],
    [0.454369, 0.473533, 0.072098],
    [-0.009628, -0.005698, 1.015326],
];

/// CIE D50 white point (XYZ, Y=1).
pub const D50_XYZ: [f32; 3] = [0.96422, 1.0, 0.82521];
/// CIE D55 white point (XYZ, Y=1).
pub const D55_XYZ: [f32; 3] = [0.95682, 1.0, 0.92149];
/// CIE D65 white point (XYZ, Y=1).
/// Derived from xy=(0.3127, 0.3290): X=0.3127/0.3290, Z=(1-0.3127-0.3290)/0.3290
pub const D65_XYZ: [f32; 3] = [0.95047, 1.0, 1.08883];

/// sRGB whitepoint as xy chromaticity (matches Python colour-science).
pub const SRGB_WHITE_XY: (f32, f32) = (0.3127, 0.329);
/// Convert xy chromaticity to XYZ (Y=1).
pub fn xy_to_xyz(x: f32, y: f32) -> [f32; 3] {
    if y <= 0.0 {
        return [0.0, 1.0, 0.0];
    }
    [x / y, 1.0, (1.0 - x - y) / y]
}

/// Convert xy chromaticity to XYZ (Y=1) in f64.
pub fn xy_to_xyz_f64(x: f64, y: f64) -> [f64; 3] {
    if y <= 0.0 {
        return [0.0, 1.0, 0.0];
    }
    [x / y, 1.0, (1.0 - x - y) / y]
}

/// Apply 3x3 matrix to RGB triple.
#[inline]
pub fn mat3_mul(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Chromatic adaptation from source white to destination white using CAT02.
/// Computes in f64 internally for precision, returns f32.
pub fn chromatic_adaptation_matrix(src_white: [f32; 3], dst_white: [f32; 3]) -> [[f32; 3]; 3] {
    // High-precision CAT02 matrices (f64)
    const FWD: [[f64; 3]; 3] = [
        [0.7328, 0.4296, -0.1624],
        [-0.7036, 1.6975, 0.0061],
        [0.003, 0.0136, 0.9834],
    ];
    const INV: [[f64; 3]; 3] = [
        [1.096123820835514, -0.278869000218287, 0.182745179382773],
        [0.454369041975359, 0.473533154307412, 0.072097803717229],
        [-0.009627608738429, -0.005698031216113, 1.015325639954543],
    ];

    let sw = [
        src_white[0] as f64,
        src_white[1] as f64,
        src_white[2] as f64,
    ];
    let dw = [
        dst_white[0] as f64,
        dst_white[1] as f64,
        dst_white[2] as f64,
    ];

    // src/dst → LMS
    let mut src_lms = [0.0f64; 3];
    let mut dst_lms = [0.0f64; 3];
    for i in 0..3 {
        src_lms[i] = FWD[i][0] * sw[0] + FWD[i][1] * sw[1] + FWD[i][2] * sw[2];
        dst_lms[i] = FWD[i][0] * dw[0] + FWD[i][1] * dw[1] + FWD[i][2] * dw[2];
    }

    let gain = [
        dst_lms[0] / src_lms[0],
        dst_lms[1] / src_lms[1],
        dst_lms[2] / src_lms[2],
    ];

    // M_adapt = INV * diag(gain) * FWD
    let mut result = [[0.0f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let sum = INV[i][0] * gain[0] * FWD[0][j]
                + INV[i][1] * gain[1] * FWD[1][j]
                + INV[i][2] * gain[2] * FWD[2][j];
            result[i][j] = sum as f32;
        }
    }
    result
}

/// Chromatic adaptation in full f64 precision, returning f64 matrix.
pub fn chromatic_adaptation_matrix_f64(src_white: [f64; 3], dst_white: [f64; 3]) -> [[f64; 3]; 3] {
    const FWD: [[f64; 3]; 3] = [
        [0.7328, 0.4296, -0.1624],
        [-0.7036, 1.6975, 0.0061],
        [0.003, 0.0136, 0.9834],
    ];
    const INV: [[f64; 3]; 3] = [
        [1.096123820835514, -0.278869000218287, 0.182745179382773],
        [0.454369041975359, 0.473533154307412, 0.072097803717229],
        [-0.009627608738429, -0.005698031216113, 1.015325639954543],
    ];
    von_kries(src_white, dst_white, &FWD, &INV)
}

/// Bradford white adaptation used by ICC RGB matrix profiles.
pub fn chromatic_adaptation_matrix_bradford_f64(
    src_white: [f64; 3],
    dst_white: [f64; 3],
) -> [[f64; 3]; 3] {
    const FWD: [[f64; 3]; 3] = [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ];
    const INV: [[f64; 3]; 3] = [
        [0.9869929054667123, -0.1470542564209901, 0.1599626516637312],
        [0.4323052697233945, 0.5183602715367776, 0.0492912282128556],
        [-0.0085286645751773, 0.0400428216540849, 0.96848669578755],
    ];
    von_kries(src_white, dst_white, &FWD, &INV)
}

/// CAT16 (Li et al. 2017) von Kries chromatic adaptation. Same form as
/// `chromatic_adaptation_matrix_f64` (CAT02) but with the CIECAM16 cone
/// matrix `M16`, which avoids CAT02's cone-primary instabilities around
/// blue/violet. Matches colour-science's
/// `matrix_chromatic_adaptation_VonKries(..., transform="CAT16")`.
pub fn chromatic_adaptation_matrix_cat16_f64(
    src_white: [f64; 3],
    dst_white: [f64; 3],
) -> [[f64; 3]; 3] {
    const FWD: [[f64; 3]; 3] = [
        [0.401288, 0.650173, -0.051461],
        [-0.250268, 1.204414, 0.045854],
        [-0.002079, 0.048952, 0.953127],
    ];
    const INV: [[f64; 3]; 3] = [
        [1.8620678550872327, -1.0112546305316843, 0.14918677544445175],
        [
            0.3875265432361372,
            0.6214474419314753,
            -0.008973985167612516,
        ],
        [
            -0.015841498849333863,
            -0.03412293802851557,
            1.0499644368778496,
        ],
    ];
    von_kries(src_white, dst_white, &FWD, &INV)
}

/// Shared von Kries adaptation: `inv · diag(dst_lms/src_lms) · fwd`, where
/// `fwd`/`inv` are the cone matrix and its inverse for the chosen transform.
fn von_kries(
    src_white: [f64; 3],
    dst_white: [f64; 3],
    fwd: &[[f64; 3]; 3],
    inv: &[[f64; 3]; 3],
) -> [[f64; 3]; 3] {
    let mut src_lms = [0.0f64; 3];
    let mut dst_lms = [0.0f64; 3];
    for i in 0..3 {
        src_lms[i] = fwd[i][0] * src_white[0] + fwd[i][1] * src_white[1] + fwd[i][2] * src_white[2];
        dst_lms[i] = fwd[i][0] * dst_white[0] + fwd[i][1] * dst_white[1] + fwd[i][2] * dst_white[2];
    }
    let gain = [
        dst_lms[0] / src_lms[0],
        dst_lms[1] / src_lms[1],
        dst_lms[2] / src_lms[2],
    ];

    let mut result = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            result[i][j] = inv[i][0] * gain[0] * fwd[0][j]
                + inv[i][1] * gain[1] * fwd[1][j]
                + inv[i][2] * gain[2] * fwd[2][j];
        }
    }
    result
}

/// Build a full RGB→RGB conversion matrix:
/// src_RGB → src_XYZ → adapted_XYZ → dst_XYZ → dst_RGB
pub fn rgb_to_rgb_matrix(
    src_to_xyz: &[[f32; 3]; 3],
    src_white: [f32; 3],
    xyz_to_dst: &[[f32; 3]; 3],
    dst_white: [f32; 3],
) -> [[f32; 3]; 3] {
    let adapt = chromatic_adaptation_matrix(src_white, dst_white);

    // Combined = xyz_to_dst * adapt * src_to_xyz
    let mut tmp = [[0.0f32; 3]; 3];
    mat3_mul3(&adapt, src_to_xyz, &mut tmp);

    let mut result = [[0.0f32; 3]; 3];
    mat3_mul3(xyz_to_dst, &tmp, &mut result);
    result
}

/// Multiply two 3x3 matrices: out = a * b
fn mat3_mul3(a: &[[f32; 3]; 3], b: &[[f32; 3]; 3], out: &mut [[f32; 3]; 3]) {
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::precision::{from_f64, srgb_decode, srgb_encode};

    #[test]
    fn acescg_matrices_match_the_aces_primaries_white_and_ap0_transform() {
        let forward = ACESCG_TO_XYZ_F64;
        let inverse = XYZ_TO_ACESCG_F64;
        for product in [
            mat3_product_f64(forward, inverse),
            mat3_product_f64(inverse, forward),
        ] {
            for (i, row) in product.iter().enumerate() {
                for (j, value) in row.iter().enumerate() {
                    let expected = if i == j { 1.0 } else { 0.0 };
                    assert!((value - expected).abs() < 1e-12);
                }
            }
        }
        let via_ap0 = mat3_product_f64(ACES_TO_XYZ_F64, AP1_TO_AP0_REFERENCE);
        let white = xy_to_xyz_f64(0.32168, 0.33767);
        for (i, row) in forward.iter().enumerate() {
            assert!((row.iter().sum::<f64>() - white[i]).abs() < 1e-15);
            for (j, value) in row.iter().enumerate() {
                assert!((value - via_ap0[i][j]).abs() < 1e-9);
            }
        }
        for (col, (x, y)) in [(0.713, 0.293), (0.165, 0.830), (0.128, 0.044)]
            .into_iter()
            .enumerate()
        {
            let sum: f64 = forward.iter().map(|row| row[col]).sum();
            assert!((forward[0][col] / sum - x).abs() < 1e-15);
            assert!((forward[1][col] / sum - y).abs() < 1e-15);
        }
        let space = RgbColorSpace::AcesCg;
        assert_eq!(RgbColorSpace::from_name(space.name()), Some(space));
        assert_eq!(RgbColorSpace::from_name("AP1"), Some(space));
        assert!(space.is_linear_working_space());
        assert_eq!(space.transfer(), crate::precision::TransferFunction::Linear);
    }

    /// CAT16 adaptation matches colour-science's
    /// `matrix_chromatic_adaptation_VonKries(transform="CAT16")` for the
    /// ProPhoto-white → D55 case used by the input projection.
    #[test]
    fn cat16_matches_colour() {
        let src = [0.9642956764295677, 1.0, 0.8251046025104605]; // ProPhoto white
        let dst = [0.9567982961086806, 1.0, 0.9213965001151279]; // D55
        let got = chromatic_adaptation_matrix_cat16_f64(src, dst);
        let want = [
            [
                0.9955740273098072,
                -0.016544957254590615,
                0.01613798204777648,
            ],
            [
                -0.0022206862456965637,
                1.0026392099167525,
                -0.0006033317106774956,
            ],
            [
                -0.00013585839424725028,
                0.0054854466982645,
                1.1102132484680078,
            ],
        ];
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (got[i][j] - want[i][j]).abs() < 1e-12,
                    "[{i}][{j}] got {} want {}",
                    got[i][j],
                    want[i][j]
                );
            }
        }
    }

    #[test]
    fn test_srgb_roundtrip() {
        for &v in &[0.0_f64, 0.001, 0.01, 0.1, 0.18, 0.5, 0.9, 1.0] {
            let s = from_f64(v);
            let encoded = srgb_encode(s);
            let decoded = srgb_decode(encoded);
            assert!(
                (s - decoded).abs() < from_f64(1e-5),
                "roundtrip failed for {v}: encoded={encoded}, decoded={decoded}"
            );
        }
    }

    #[test]
    fn test_identity_adaptation() {
        let m = chromatic_adaptation_matrix(D65_XYZ, D65_XYZ);
        for (i, row) in m.iter().enumerate() {
            for (j, &value) in row.iter().enumerate() {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (value - expected).abs() < 1e-4,
                    "identity adaptation [{i}][{j}]: expected {expected}, got {value}"
                );
            }
        }
    }

    #[test]
    fn test_srgb_xyz_roundtrip() {
        let rgb = [0.5, 0.3, 0.8];
        let xyz = mat3_mul(&SRGB_TO_XYZ, rgb);
        let rgb2 = mat3_mul(&XYZ_TO_SRGB, xyz);
        for i in 0..3 {
            assert!(
                (rgb[i] - rgb2[i]).abs() < 1e-5,
                "RGB roundtrip failed channel {i}: {:.6} vs {:.6}",
                rgb[i],
                rgb2[i]
            );
        }
    }

    #[test]
    fn wide_gamut_matrices_round_trip_in_both_precisions() {
        for (space, forward, inverse) in [
            (
                RgbColorSpace::DisplayP3,
                DISPLAY_P3_TO_XYZ,
                XYZ_TO_DISPLAY_P3,
            ),
            (RgbColorSpace::AdobeRgb, ADOBE_RGB_TO_XYZ, XYZ_TO_ADOBE_RGB),
            (RgbColorSpace::ProPhotoRgb, PROPHOTO_TO_XYZ, XYZ_TO_PROPHOTO),
            (RgbColorSpace::AcesCg, ACESCG_TO_XYZ, XYZ_TO_ACESCG),
        ] {
            let mul64 = |matrix: [[f64; 3]; 3], rgb: [f64; 3]| {
                matrix.map(|row| row.into_iter().zip(rgb).map(|(a, b)| a * b).sum::<f64>())
            };
            for rgb in [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [0.03, 0.34, 0.81]] {
                let restored = mul64(space.xyz_to_rgb(), mul64(space.rgb_to_xyz(), rgb));
                let rgb32 = rgb.map(|v| v as f32);
                let restored32 = mat3_mul(&inverse, mat3_mul(&forward, rgb32));
                for i in 0..3 {
                    assert!((restored[i] - rgb[i]).abs() < 1e-5, "{space:?}: {rgb:?}");
                    assert!(
                        (restored32[i] - rgb32[i]).abs() < 1e-5,
                        "{space:?}: {rgb:?}"
                    );
                }
            }
        }
    }
}
