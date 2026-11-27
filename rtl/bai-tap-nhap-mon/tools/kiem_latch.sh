#!/bin/bash
# ============================================================
# kiem_latch.sh — Kiểm LATCH và đếm flip-flop bằng Yosys (tổng hợp thử)
# Dùng (đứng trong rtl/bai-tap-nhap-mon):   ./tools/kiem_latch.sh
# Cần: brew install yosys
# Icarus chỉ MÔ PHỎNG nên không báo latch. Yosys tổng hợp RTL thành cổng
# logic, nên thấy được: mạch tổ hợp có sinh latch không ("Latch inferred",
# cell $_DLATCH_), mạch tuần tự có bao nhiêu flip-flop ($_DFF_, $_SDFF_...).
# Chỉ đọc file RTL (bỏ tb_*.v và file đột biến của Bài 10).
# ============================================================
cd "$(dirname "$0")/.."
printf "%-22s %-15s %6s %4s  %s\n" "bài" "module" "latch" "FF" "loại FF"
for d in bai*/; do
  for f in "$d"*.v; do
    [ -e "$f" ] || continue
    case "$(basename "$f")" in tb_*|fa_dot_bien.v) continue;; esac
    for m in $(grep -oE '^module +[a-zA-Z0-9_]+' "$f" | awk '{print $2}'); do
      out=$(yosys -p "read_verilog -sv $f; hierarchy -top $m; proc; opt_clean; techmap; opt -fast; stat" 2>&1)
      latch=$(echo "$out" | grep -E '^\s+\$_DLATCH' | awk '{s+=$NF} END {print s+0}')
      ff=$(echo "$out" | grep -E '^\s+\$_(S|A)?DFFE?_' | awk '{s+=$NF} END {print s+0}')
      loai=$(echo "$out" | grep -oE '^\s+\$_(S|A)?DFFE?_[A-Z0-9]+' | awk '{print $1}' | sort -u | tr '\n' ' ')
      printf "%-22s %-15s %6s %4s  %s\n" "${d%/}" "$m" "$latch" "$ff" "$loai"
    done
  done
done
echo "latch phải = 0 ở mọi dòng. Loại FF (Yosys): \$_DFF_PP0 = reset bất đồng bộ về 0,"
echo "\$_SDFF_ = reset đồng bộ, thêm chữ E = có chân enable."
