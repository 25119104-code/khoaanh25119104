# NCKH sinh viên 2027 — Đề tài 5: bộ mô tả lớp CNN (context) trên FPGA

Chủ nhiệm: Nguyễn Trần Anh Khoa · GVHD: ThS. Huỳnh Hoàng Hà · Kit dự kiến: Sipeed Tang Nano 1K (Gowin GW1NZ-1).

Thư mục này là **phần chuẩn bị** trước khi bắt tay làm. Chưa có RTL của đề tài.

| File | Nội dung |
|---|---|
| `chuan-bi-gap-thay-20261128.md` | **Đọc trước buổi gặp Thầy 28/11:** tóm tắt 1 phút, mạch chung, context v0, 2 context thử nghiệm, ràng buộc kit 1K (đo thật), các hướng đi, tổng quan nghiên cứu, câu hỏi cho Thầy, kế hoạch |
| `so-do-khoi.png` / `.svg` / `.dot` | Sơ đồ khối mạch chung (sinh từ `.dot` bằng Graphviz) |
| `tinh_kha_thi.py` | Tính kích thước, bộ nhớ, MAC, chu kỳ (ước lượng), mã hoá context, kiểm 11 context lỗi (đủ 8 mã), bề rộng accumulator |
| `ket-qua-tinh-kha-thi.txt` | Kết quả chạy `tinh_kha_thi.py` |
| `tai-lieu-tham-khao.md` | 6 tài liệu của thuyết minh (đã tra lại) + 14 tài liệu bổ sung, DOI, link đọc miễn phí, danh sách xin qua pidantuan |
| `uoc-luong-tai-nguyen/` | 3 phương án MAC (int8 có dấu, acc 24 bit) + `tb_mac_tuan_tu.v` (kiểm 65.536 cặp) + script đo LUT/FF/Fmax trên GW1NZ-1 bằng Yosys + nextpnr + Apicula |

Không lưu thông tin cá nhân (CCCD, số điện thoại) trong thư mục này. Thuyết minh gốc nằm trên Drive của Thầy.
