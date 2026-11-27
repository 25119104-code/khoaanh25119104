#!/bin/bash
# ============================================================
# do_tai_nguyen.sh — Đo tài nguyên 3 phương án MAC trên GW1NZ-1 (Tang Nano 1K)
# bằng công cụ mã nguồn mở: Yosys (synth_gowin) + nextpnr-himbaechel + Apicula.
# Cài trên Mac (không cần Gowin EDA, không cần Vivado):
#   pip install yowasp-yosys yowasp-nextpnr-himbaechel-gowin apycula
# Chạy (đứng trong thư mục này):  ./do_tai_nguyen.sh
# -nodsp: GW1NZ-1 không có khối nhân cứng; không có cờ này synth_gowin sinh ô MULT9X9
#         và bước đặt-đi dây báo lỗi "no BELs remaining to implement cell type MULT9X9".
# ============================================================
cd "$(dirname "$0")"
YOSYS=$(command -v yowasp-yosys || command -v yosys)
PNR=$(command -v yowasp-nextpnr-himbaechel-gowin || command -v nextpnr-himbaechel)
DEV=GW1NZ-LV1QN48C6/I5
TAM=tam_do                # file trung gian (json, log); xoá khi chạy xong
mkdir -p $TAM
do_mot () {   # $1 = top, còn lại = file nguồn
  top=$1; shift
  "$YOSYS" -q -p "read_verilog $*; synth_gowin -nodsp -top $top -json $TAM/$top.json" > /dev/null 2>&1
  "$PNR" --json $TAM/$top.json --write $TAM/$top.pnr.json --device $DEV --vopt cst=tn1k.cst --freq 27 > $TAM/$top.log 2>&1
  kq=$?
  echo "== $top ($( [ $kq = 0 ] && echo 'đặt-đi dây được' || echo 'KHÔNG đặt-đi dây được' ))"
  awk '/Device utilisation/{f=1} f&&/LUT4:|DFF:|ALU:/{gsub(/Info: */,""); print}' $TAM/$top.log | sort -u
  grep "Max frequency" $TAM/$top.log | tail -1 | sed 's/Info: */   /'
}
do_mot top_mac1 top_mac1.v mac1.v        # 1 bộ nhân 8×8 song song, 1 MAC/chu kỳ
do_mot top_tt   mac_tuan_tu.v            # bộ nhân dịch-cộng, 8 chu kỳ/tích
do_mot top_mac9 top_mac9.v mac9.v        # 9 bộ nhân song song (1 điểm conv 3×3 mỗi chu kỳ)
rm -rf $TAM
