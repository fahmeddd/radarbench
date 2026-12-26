"""ASTERIX item layouts for :mod:`radarbench.devices.asterix`: which bits mean what.

Category 048 edition 1.32 (1 July 2024) and category 062 edition 1.21 (5 June 2025) of the public
EUROCONTROL specification. Made from the machine-readable definitions of the asterix-specs project
(https://github.com/zoranbosnjak/asterix-specs), whose licence is at the end of this file.

``NAME:bits`` with ``u``/``s`` = unsigned/signed number, ``*a/b`` = size of one step (in the standard's own
unit: NM, degrees, s, m/s, ft ...), ``a`` = 8-bit text, ``i`` = 6-bit text, ``o`` = octal digits,
``h`` = hex; ``-n`` = n spare bits. ``EXT`` = grows one byte at a time (``FX`` = "more follows" bit),
``REP`` = counted list, ``REPFX`` = list with a "more follows" bit per entry, ``EXPL`` = own length byte,
a dict = optional sub-items announced by leading presence bits.
"""

# fmt: off
# ruff: noqa: E501

EDITION_48 = "1.32"
UAP_48 = ['010', '140', '020', '040', '070', '090', '130', '220', '240', '250', '161', '042', '200', '170', '210', '030', '080', '100', '110', '120', '230', '260', '055', '050', '065', '060', 'SP', 'RE']
ITEMS_48 = {
    "010": "SAC:8 SIC:8",  # Data Source Identifier
    "020": "EXT TYP:3 SIM:1 RDP:1 SPI:1 RAB:1 FX TST:1 ERR:1 XPP:1 ME:1 MI:1 FOEFRI:2 FX ADSB_EP:1 ADSB_VAL:1 SCN_EP:1 SCN_VAL:1 PAI_EP:1 PAI_VAL:1 -1 FX ACASXV_EP:1 ACASXV_VAL:4 POXPR_EP:1 POXPR_VAL:1 FX POACT_EP:1 POACT_VAL:1 DTFXPR_EP:1 DTFXPR_VAL:1 DTFACT_EP:1 DTFACT_VAL:1 -1 FX IRMXPR_EP:1 IRMXPR_VAL:1 IRMACT_EP:1 IRMACT_VAL:1 -3 FX",  # Target Report Descriptor
    "030": "REPFX value:7",  # Warning/Error Conditions and Target Classification
    "040": "RHO:16u*1/256 THETA:16u*360/65536",  # Measured Position in Polar Co-ordinates
    "042": "X:16s*1/128 Y:16s*1/128",  # Calculated Position in Cartesian Co-ordinates
    "050": "V:1 G:1 L:1 -1 MODE2:12o",  # Mode-2 Code in Octal Representation
    "055": "V:1 G:1 L:1 MODE1:5",  # Mode-1 Code in Octal Representation
    "060": "-4 QA4:1 QA2:1 QA1:1 QB4:1 QB2:1 QB1:1 QC4:1 QC2:1 QC1:1 QD4:1 QD2:1 QD1:1",  # Mode-2 Code Confidence Indicator
    "065": "-3 QA4:1 QA2:1 QA1:1 QB2:1 QB1:1",  # Mode-1 Code Confidence Indicator
    "070": "V:1 G:1 L:1 -1 MODE3A:12o",  # Mode-3/A Code in Octal Representation
    "080": "-4 QA4:1 QA2:1 QA1:1 QB4:1 QB2:1 QB1:1 QC4:1 QC2:1 QC1:1 QD4:1 QD2:1 QD1:1",  # Mode-3/A Code Confidence Indicator
    "090": "V:1 G:1 FL:14s*1/4",  # Flight Level in Binary Representation
    "100": "V:1 G:1 -2 MODEC:12 -4 QC1:1 QA1:1 QC2:1 QA2:1 QC4:1 QA4:1 QB1:1 QD1:1 QB2:1 QD2:1 QB4:1 QD4:1",  # Mode-C Code and Code Confidence Indicator
    "110": "-2 3DH:14s*25",  # Height Measured by a 3D Radar
    "120": {  # Radial Doppler Speed
        "CAL": "D:1 -5 CAL:10s",
        "RDS": "REP DOP:16u AMB:16u FRQ:16u",
    },
    "130": {  # Radar Plot Characteristics
        "SRL": "SRL:8u*360/8192",
        "SRR": "SRR:8u",
        "SAM": "SAM:8s",
        "PRL": "PRL:8u*360/8192",
        "PAM": "PAM:8s",
        "RPD": "RPD:8s*1/256",
        "APD": "APD:8s*360/16384",
    },
    "140": "value:24u*1/128",  # Time of Day
    "161": "-4 TRN:12",  # Track Number
    "170": "EXT CNF:1 RAD:2 DOU:1 MAH:1 CDM:2 FX TRE:1 GHO:1 SUP:1 TCC:1 -3 FX",  # Track Status
    "200": "GSP:16u*1/16384 HDG:16u*360/65536",  # Calculated Track Velocity in Polar Co-ordinates
    "210": "SIGX:8u*1/128 SIGY:8u*1/128 SIGV:8u*1/16384 SIGH:8u*360/4096",  # Track Quality
    "220": "value:24",  # Aircraft Address
    "230": "COM:3 STAT:3 SI:1 -1 MSSC:1 ARC:1 AIC:1 B1A:1 B1B:4",  # Communications/ACAS Capability and Flight Status
    "240": "value:48i",  # Aircraft Identification
    "250": "REP MBDATA:56 BDS1:4 BDS2:4",  # BDS Register Data
    "260": "value:56",  # ACAS Resolution Advisory Report
    "RE": "EXPL",  # Reserved Expansion Field
    "SP": "EXPL",  # Special Purpose Field
}

EDITION_62 = "1.21"
UAP_62 = ['010', None, '015', '070', '105', '100', '185', '210', '060', '245', '380', '040', '080', '290', '200', '295', '136', '130', '135', '220', '390', '270', '300', '110', '120', '510', '500', '340', None, None, None, None, None, 'RE', 'SP']
ITEMS_62 = {
    "010": "SAC:8 SIC:8",  # Data Source Identifier
    "015": "value:8",  # Service Identification
    "040": "value:16",  # Track Number
    "060": "V:1 G:1 CH:1 -1 MODE3A:12o",  # Track Mode 3/A Code
    "070": "value:24u*1/128",  # Time Of Track Information
    "080": "EXT MON:1 SPI:1 MRH:1 SRC:3 CNF:1 FX SIM:1 TSE:1 TSB:1 FPC:1 AFF:1 STP:1 KOS:1 FX AMA:1 MD4:2 ME:1 MI:1 MD5:2 FX CST:1 PSR:1 SSR:1 MDS:1 ADS:1 SUC:1 AAC:1 FX SDS:2 EMS:3 PFT:1 FPLT:1 FX DUPT:1 DUPF:1 DUPM:1 SFC:1 IDD:1 IEC:1 MLAT:1 FX M5I:1 -6 FX",  # Track Status
    "100": "X:24s*1/2 Y:24s*1/2",  # Calculated Track Position (Cartesian)
    "105": "LAT:32s*180/33554432 LON:32s*180/33554432",  # Calculated Position In WGS-84 Co-ordinates
    "110": {  # Mode 5 Data Reports and Extended Mode 1 Code
        "SUM": "M5:1 ID:1 DA:1 M1:1 M2:1 M3:1 MC:1 X:1",
        "PMN": "-2 PIN:14 -3 NAT:5 -2 MIS:6",
        "POS": "LAT:24s*180/8388608 LON:24s*180/8388608",
        "GA": "-1 RES:1 GA:14s*25",
        "EM1": "-4 EM1:12o",
        "TOS": "TOS:8s*1/128",
        "XP": "-3 X5:1 XC:1 X3:1 X2:1 X1:1",
    },
    "120": "-4 MODE2:12o",  # Track Mode 2 Code
    "130": "value:16s*25/4",  # Calculated Track Geometric Altitude
    "135": "QNH:1 CTBA:15s*1/4",  # Calculated Track Barometric Altitude
    "136": "value:16s*1/4",  # Measured Flight Level
    "185": "VX:16s*1/4 VY:16s*1/4",  # Calculated Track Velocity (Cartesian)
    "200": "TRANS:2 LONG:2 VERT:2 ADF:1 -1",  # Mode of Movement
    "210": "AX:8s*1/4 AY:8s*1/4",  # Calculated Acceleration (Cartesian)
    "220": "value:16s*25/4",  # Calculated Rate of Climb/Descent
    "245": "STI:2 -6 CHR:48i",  # Target Identification
    "270": "EXT LENGTH:7u FX ORIENTATION:7u*360/128 FX WIDTH:7u FX",  # Target Size and Orientation
    "290": {  # System Track Update Ages
        "TRK": "TRK:8u*1/4",
        "PSR": "PSR:8u*1/4",
        "SSR": "SSR:8u*1/4",
        "MDS": "MDS:8u*1/4",
        "ADS": "ADS:16u*1/4",
        "ES": "ES:8u*1/4",
        "VDL": "VDL:8u*1/4",
        "UAT": "UAT:8u*1/4",
        "LOP": "LOP:8u*1/4",
        "MLT": "MLT:8u*1/4",
    },
    "295": {  # Track Data Ages
        "MFL": "MFL:8u*1/4",
        "MD1": "MD1:8u*1/4",
        "MD2": "MD2:8u*1/4",
        "MDA": "MDA:8u*1/4",
        "MD4": "MD4:8u*1/4",
        "MD5": "MD5:8u*1/4",
        "MHG": "MHG:8u*1/4",
        "IAS": "IAS:8u*1/4",
        "TAS": "TAS:8u*1/4",
        "SAL": "SAL:8u*1/4",
        "FSS": "FSS:8u*1/4",
        "TID": "TID:8u*1/4",
        "COM": "COM:8u*1/4",
        "SAB": "SAB:8u*1/4",
        "ACS": "ACS:8u*1/4",
        "BVR": "BVR:8u*1/4",
        "GVR": "GVR:8u*1/4",
        "RAN": "RAN:8u*1/4",
        "TAR": "TAR:8u*1/4",
        "TAN": "TAN:8u*1/4",
        "GSP": "GSP:8u*1/4",
        "VUN": "VUN:8u*1/4",
        "MET": "MET:8u*1/4",
        "EMC": "EMC:8u*1/4",
        "POS": "POS:8u*1/4",
        "GAL": "GAL:8u*1/4",
        "PUN": "PUN:8u*1/4",
        "MB": "MB:8u*1/4",
        "IAR": "IAR:8u*1/4",
        "MAC": "MAC:8u*1/4",
        "BPS": "BPS:8u*1/4",
    },
    "300": "value:8",  # Vehicle Fleet Identification
    "340": {  # Measured Information
        "SID": "SAC:8 SIC:8",
        "POS": "RHO:16u*1/256 THETA:16u*360/65536",
        "HEIGHT": "HEIGHT:16s*25",
        "MDC": "V:1 G:1 LMC:14s*1/4",
        "MDA": "V:1 G:1 L:1 -1 MODE3A:12o",
        "TYP": "TYP:3 SIM:1 RAB:1 TST:1 -2",
    },
    "380": {  # Aircraft Derived Data
        "ADR": "ADR:24",
        "ID": "ID:48i",
        "MHG": "MHG:16u*360/65536",
        "IAS": "IM:1 IAS:15",
        "TAS": "TAS:16u",
        "SAL": "SAS:1 SRC:2 ALT:13s*25",
        "FSS": "MV:1 AH:1 AM:1 ALT:13s*25",
        "TIS": "EXT NAV:1 NVB:1 -5 FX",
        "TID": "REP TCA:1 NC:1 TCPN:6 ALT:16s*10 LAT:24s*180/8388608 LON:24s*180/8388608 PT:4 TD:2 TRA:1 TOA:1 TOV:24u TTR:16u*1/100",
        "COM": "COM:3 STAT:3 -2 SSC:1 ARC:1 AIC:1 B1A:1 B1B:4",
        "SAB": "AC:2 MN:2 DC:2 GBS:1 -6 STAT:3",
        "ACS": "ACS:56h",
        "BVR": "BVR:16s*25/4",
        "GVR": "GVR:16s*25/4",
        "RAN": "RAN:16s*1/100",
        "TAR": "TI:2 -6 ROT:7s*1/4 -1",
        "TAN": "TAN:16u*360/65536",
        "GS": "GS:16s*1/16384",
        "VUN": "VUN:8",
        "MET": "WS:1 WD:1 TMP:1 TRB:1 -4 WSD:16u WDD:16u TMPD:16s*1/4 TRBD:8u",
        "EMC": "EMC:8",
        "POS": "LAT:24s*180/8388608 LON:24s*180/8388608",
        "GAL": "GAL:16s*25/4",
        "PUN": "-4 PUN:4",
        "BDSDATA": "REP BDSDATA:64h",
        "IAR": "IAR:16u",
        "MAC": "MAC:16u*1/125",
        "BPS": "-4 BPS:12u*1/10",
    },
    "390": {  # Flight Plan Related Data
        "TAG": "SAC:8 SIC:8",
        "CS": "CS:56a",
        "IFI": "TYP:2 -3 NBR:27u",
        "FCT": "GATOAT:2 FR1FR2:2 RVSM:2 HPR:1 -1",
        "TAC": "TAC:32a",
        "WTC": "WTC:8a",
        "DEP": "DEP:32a",
        "DST": "DST:32a",
        "RDS": "NU1:8a NU2:8a LTR:8a",
        "CFL": "CFL:16u*1/4",
        "CTL": "CENTRE:8 POSITION:8",
        "TOD": "REP TYP:5 DAY:2 -4 HOR:5u -2 MIN:6u AVS:1 -1 SEC:6u",
        "AST": "AST:48a",
        "STS": "EMP:2 AVL:2 -4",
        "STD": "STD:56a",
        "STA": "STA:56a",
        "PEM": "-3 VA:1 MODE3A:12o",
        "PEC": "PEC:56a",
    },
    "500": {  # Estimated Accuracies
        "APC": "X:16u*1/2 Y:16u*1/2",
        "COV": "COV:16s*1/2",
        "APW": "LAT:16u*180/33554432 LON:16u*180/33554432",
        "AGA": "AGA:8u*25/4",
        "ABA": "ABA:8u*1/4",
        "ATV": "X:8u*1/4 Y:8u*1/4",
        "AA": "X:8u*1/4 Y:8u*1/4",
        "ARC": "ARC:8u*25/4",
    },
    "510": "REPFX IDENT:8 TRACK:15",  # Composed Track Number
    "RE": "EXPL",  # Reserved Expansion Field
    "SP": "EXPL",  # Special Purpose Field
}

# asterix-specs licence:
#
# Copyright (c) 2019, KZPS
#
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
#     * Redistributions of source code must retain the above copyright
#       notice, this list of conditions and the following disclaimer.
#
#     * Redistributions in binary form must reproduce the above
#       copyright notice, this list of conditions and the following
#       disclaimer in the documentation and/or other materials provided
#       with the distribution.
#
#     * Neither the name of the copyright holder nor the names of other
#       contributors may be used to endorse or promote products derived
#       from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
