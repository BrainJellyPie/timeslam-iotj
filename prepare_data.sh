#!/bin/sh
# Raw data and third-party code -> .cache/data and .cache/repos. Files that already exist are kept.
# Needs curl, unzip, gzip, awk, about 2.7 GB of downloads and about 15 GB of disk space with the files that the next steps derive.
set -e; cd "$(dirname "$0")"; mkdir -p .cache/data/ss/luce .cache/repos; cd .cache/data; Z=https://zenodo.org/api/records
get() { [ -s "$1" ] || { echo "download $1"; curl -fL --retry 3 -o "$1.part" "$2" && mv "$1.part" "$1"; }; }
# Freiburg, Novi Sad, Beijing
get frei.csv "$Z/12732565/files/Freiburg_AWS_20220901_20230831_gap_filled_data_ta_rh_Plein_et_al.csv/content"
get novi.zip "$Z/7738094/files/NSUNET_Ta%20dataset_and_site%20metadata.zip/content"
get bj.zip "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"
# Lausanne: one text file per station
get sscope.zip "$Z/2654726/files/Sensorscope.zip/content"
if ! ls ss/luce/*.txt > /dev/null 2>&1; then (cd ss && unzip -q -o ../sscope.zip 'Sensorscope/luce_stations_*' && for z in Sensorscope/luce_stations_*.zip; do unzip -q -o -j "$z" -d luce; done); fi
# Brussels: stations of the WOW-BE archive in the region around the city
for m in 2025_10 2025_11 2025_12; do
  get wow_$m.csv.gz "$Z/24711881/files/observations_${m}_public.csv.gz/content"
  [ -s wowb_$m.csv ] || { gzip -dc wow_$m.csv.gz | awk -F, -v OFS=, 'NR==1{for(i=1;i<=NF;i++)c[$i]=i; next} {la=$c["latitude"]; lo=$c["longitude"]; if(la>50.55 && la<51.25 && lo>3.6 && lo<5.2) print $c["site_id"],$c["dateutc"],$c["created_at"],$c["tempf"],$c["humidity"],$c["baromin"],$c["absbaromin"],la,lo,$c["altitude"]}' > wowb_$m.part && mv wowb_$m.part wowb_$m.csv; }
done
# Public code of three comparison methods (Mantis comes with the Python package mantis-tsfm), at the versions that were used
cd ../repos
repo() { [ -d "$2" ] || { echo "download $2"; curl -fL --retry 3 -o "$2.zip" "https://codeload.github.com/$1/$2/zip/$3" && unzip -q -o "$2.zip" && mv "$2-$3" "$2" && rm "$2.zip"; }; }
repo SherylHYX GNN_Sync 6addb807c2785a632d0be51acd866d7aba2e8a10
repo yuezhihan ts2vec b0088e14a99706c05451316dc6db8d3da9351163
repo seunghan96 softclt 14c638979b129075d7a1111e9f529b9a275ea394
echo "data and third-party code are in place"
