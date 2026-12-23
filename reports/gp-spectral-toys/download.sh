#!/bin/sh
# Fetch the three raw records into raw/ (about 330 MB, a few minutes). No account is needed.
#     sh download.sh && python build_targets.py raw
set -e
mkdir -p raw/jason raw/oisst raw/tc
JASON=https://www.ncei.noaa.gov/data/oceans/jason2/gdr_d/gdr_ssha
SEA=https://noaa-cdr-sea-surface-temp-optimum-interpolation-pds.s3.amazonaws.com/data/v2.1/avhrr-zarr
STORMS=https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv
# one connection per file and a limit on slow ones: NCEI stalls now and then
fetch() { xargs -P 8 -L 1 curl -sSf --retry 5 --retry-all-errors -m 60 --speed-limit 3000 --speed-time 8; }

for cycle in 268 269 270 271 272 273; do
  curl -sSf --retry 5 "$JASON/cycle$cycle/" | grep -o 'JA2_GPR[^"<> ]*\.nc' | sort -u |
    awk -F_ 'NR == FNR { keep[$1]; next } $4 in keep' passes.txt - |  # the 119 passes that cross the box
    sed "s#.*#$JASON/cycle$cycle/& -o raw/jason/&#"
done | fetch

# OISST: the one 45 by 45 degree chunk of each day that holds the box, 1 July to 10 October
for year in $(seq 2005 2024); do
  for month in 07 08 09 10; do
    last=31; [ $month = 09 ] && last=30; [ $month = 10 ] && last=10
    for day in $(seq -w 1 $last); do
      echo "$SEA/$year/$month/oisst-avhrr-v02r01.$year$month$day.zarr/sst/0.0.2.6 -o raw/oisst/$year$month$day.chunk"
    done
  done
done | fetch

curl -sSf --retry 5 "$STORMS/ibtracs.WP.list.v04r01.csv" | cut -d, -f1-30 > raw/tc/wp.csv
curl -sSf --retry 5 -o raw/land.geojson https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_land.geojson
