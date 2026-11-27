#!/usr/bin/env python3
# ============================================================
# kiem_dot_bien.py — Kiểm chính TESTBENCH bằng "đột biến" (mutation testing)
# ============================================================
# Với mỗi bài 2–9: chép thư mục bài ra chỗ tạm, CỐ TÌNH sửa sai 1 chỗ trong
# RTL, chạy lại testbench. Testbench tốt phải báo FAIL. Nếu vẫn PASS thì
# testbench có lỗ hổng. Thư mục bài gốc KHÔNG bị đụng tới.
# Chạy (đứng trong rtl/bai-tap-nhap-mon):   python3 tools/kiem_dot_bien.py
# ============================================================
import glob, os, shutil, subprocess, tempfile

DOT_BIEN = [  # (thư mục, file RTL, chuỗi gốc, chuỗi sai, mô tả lỗi)
    ("bai02_full_adder", "full_adder.v", "assign cout = (a & b) | (cin & p);", "assign cout = (a & b);",
     "cout quên nhánh cin"),
    ("bai03_mux_decoder", "mux_decoder.v", "2'd2:    y = d[2];", "2'd2:    y = d[1];",
     "MUX chọn nhầm d[1] khi sel = 2"),
    ("bai03_mux_decoder", "mux_decoder.v", "2'd3:    y = 4'b1000;", "2'd3:    y = 4'b0100;",
     "decoder a = 3 bật nhầm bit 2"),
    ("bai04_alu4", "alu4.v", "c = (a < b);", "c = (a <= b);",
     "SUB: cờ mượn sai khi a = b"),
    ("bai04_alu4", "alu4.v", "OP_SHR: begin\n                        y = {1'b0, a[3:1]};",
     "OP_SHR: begin\n                        y = {a[3], a[3:1]};", "SHR dịch số học thay vì logic"),
    ("bai05_thanh_ghi", "thanh_ghi8.v", "else if (en)", "else", "bỏ quên enable"),
    ("bai05_thanh_ghi", "thanh_ghi8.v", "if (rst)\n            q <= 8'd0;\n        else if (en)",
     "if (en)\n            q <= d;\n        else if (rst)", "enable thắng reset"),
    ("bai06_reset", "reset_ff.v", "always @(posedge clk or posedge rst) begin", "always @(posedge clk) begin",
     "async quên 'posedge rst' (thành reset đồng bộ)"),
    ("bai07_dem_mod10", "dem_mod10.v", "if (q == 4'd9) q <= 4'd0;", "if (q == 4'd10) q <= 4'd0;",
     "đếm tới 10 mới quay về"),
    ("bai07_dem_mod10", "dem_mod10.v", "if (dem == N/2 - 1 || dem == N - 1)", "if (dem == N - 1)",
     "clk_out chỉ đảo 1 lần mỗi N chu kỳ"),
    ("bai08_sipo", "sipo8.v", "q   <= {q[6:0], sin};", "q   <= {sin, q[7:1]};",
     "dịch sai chiều (LSB trước)"),
    ("bai08_sipo", "sipo8.v", "if (dem == 3'd7) valid <= 1'b1;", "if (dem == 3'd6) valid <= 1'b1;",
     "valid bật sớm 1 bit"),
    ("bai09_fsm_101", "fsm_101.v", "S101: tt_ke = x ? S1   : S10;", "S101: tt_ke = x ? S1   : S0;",
     "Moore không cho chồng lấn"),
    ("bai09_fsm_101", "fsm_101.v", "S10: tt_ke = x ? S1 : S0;       // vừa thấy",
     "S10: tt_ke = x ? S0 : S0;       // vừa thấy", "Mealy quên giữ '1' cuối"),
]

goc = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
bi_bat = 0
print(f"{'bài':<20} {'lỗi cố tình':<48} kết quả testbench")
for thu_muc, ten_file, cu, moi, mo_ta in DOT_BIEN:
    with tempfile.TemporaryDirectory() as tam:
        dich = os.path.join(tam, thu_muc)
        shutil.copytree(os.path.join(goc, thu_muc), dich)
        p = os.path.join(dich, ten_file)
        s = open(p, encoding="utf-8").read()
        assert s.count(cu) == 1, f"không tìm thấy đúng 1 chỗ '{cu}' trong {thu_muc}/{ten_file}"
        open(p, "w", encoding="utf-8").write(s.replace(cu, moi))
        nguon = sorted(glob.glob(os.path.join(dich, "*.v")))
        subprocess.run(["iverilog", "-g2012", "-o", os.path.join(dich, "sim")] + nguon,
                       check=True, capture_output=True)
        r = subprocess.run(["vvp", "-n", "sim"], cwd=dich, capture_output=True, text=True, timeout=60)
        dong = [l for l in r.stdout.splitlines() if "KẾT QUẢ" in l]
        ket = dong[-1] if dong else "(không có dòng KẾT QUẢ)"
        bat = "FAIL" in ket
        bi_bat += bat
        print(f"{thu_muc:<20} {mo_ta:<48} {'BẮT ĐƯỢC' if bat else 'LỌT!'}  [{ket.replace('KẾT QUẢ: ', '')}]")
print(f"Testbench bắt được {bi_bat}/{len(DOT_BIEN)} lỗi cố tình.")
