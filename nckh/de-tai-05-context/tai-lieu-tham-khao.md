# Đề tài 5 — Tài liệu tham khảo (tra ngày 27/11/2026)

Cột **Đọc** cho biết bài đã có bản miễn phí, hay phải xin qua pidantuan.com. Thầy dặn **chưa tải**, chỉ tích point,
nên các bài cần pidantuan để sau.

Thứ tự ưu tiên đọc: ★★★ đọc trước khi bắt tay làm, ★★ đọc khi viết tổng quan, ★ tham khảo thêm.

## A. Sáu tài liệu đã có trong thuyết minh (đã tra lại: đều tồn tại, tên và DOI khớp)

| # | Tài liệu | DOI | Đọc | Ưu tiên |
|---|---|---|---|---|
| T1 | H. L. Pham, T. D. Tran, V. T. D. Le, Y. Nakashima, "MINA: A Hardware-Efficient and Flexible Mini-InceptionNet Accelerator for ECG Classification in Wearable Devices", *IEEE TCAS-I*, 72(6):2740–2753, 2025 | 10.1109/TCSI.2025.3553837 | đóng → pidantuan | ★ |
| T2 | Phạm Văn Khoa, Đặng Phước Hải Trang, Ngô Đình Thanh, Nguyễn Quốc Khải, Nguyễn Thành Huy, "Xây dựng, phân tích hoạt động và đánh giá hiệu năng của hệ thống trên chip sử dụng Wishbone", *JTE* số 76, 04/2023 | 10.54644/jte.76.2023.1122 | miễn phí: jte.edu.vn | ★ |
| T3 | J. Deng, J. Yang, X. Wang, X. Zhang, "A Novel Instruction Driven 1-D CNN Processor for ECG Classification", *Sensors* 24(13):4376, 2024 | 10.3390/s24134376 | miễn phí: MDPI, PMC | ★★★ |
| T4 | Z. Choudhury, S. Shrivastava, L. Ramapantulu, S. Purini, "An FPGA Overlay for CNN Inference with Fine-grained Flexible Parallelism", *ACM TACO*, 2022 | 10.1145/3519598 | kiểm trên ACM DL | ★★★ |
| T5 | X. Wang và cs., "RV-SCNN: A RISC-V Processor With Customized Instruction Set for SNN and CNN Inference Acceleration on Edge Platforms", *IEEE TCAD*, 2025 | 10.1109/TCAD.2024.3472293 (theo thuyết minh) | đóng → pidantuan | ★ |
| T6 | S. Basalama, A. Sohrabizadeh, J. Wang, L. Guo, J. Cong, "FlexCNN: An End-to-end Framework for Composing CNN Accelerators on FPGA", *ACM TRETS* 16(2), 2023 | 10.1145/3570928 | miễn phí: par.nsf.gov/biblio/10399755 | ★★ |

Ghi chú T1: tác giả đầu thuộc NAIST (Nhật); đồng tác giả Trần Thị Điểm thuộc ĐH Công nghệ Thông tin – ĐHQG HCM. Câu
"có tác giả thuộc UIT" trong thuyết minh là đúng.

## B. Tài liệu bổ sung

### B1. Cấu hình theo lớp: gần đề tài 5 nhất

| # | Tài liệu | Định danh | Đọc | Ưu tiên |
|---|---|---|---|---|
| N1 | NVIDIA, *NVDLA Hardware Architectural Specification* (v1). Mỗi "hardware layer" là một bộ thanh ghi cấu hình + lệnh kích hoạt, xong thì ngắt; đa số khối có 2 nhóm thanh ghi (ping-pong) | nvdla.org/hw/v1/hwarch.html | miễn phí | ★★★ |
| N2 | Y.-H. Chen, T. Krishna, J. Emer, V. Sze, "Eyeriss: An Energy-Efficient Reconfigurable Accelerator for Deep Convolutional Neural Networks", *IEEE JSSC* 52(1):127–138, 2017 | 10.1109/JSSC.2016.2616357 | miễn phí: people.csail.mit.edu/emer/media/papers/2017.01.jssc.eyeriss_design.pdf | ★★ |

### B2. Tập lệnh / overlay: mức cao hơn context

| # | Tài liệu | Định danh | Đọc | Ưu tiên |
|---|---|---|---|---|
| N3 | K. Guo, L. Sui, J. Qiu, J. Yu, J. Wang, S. Yao, S. Han, Y. Wang, H. Yang, "Angel-Eye: A Complete Design Flow for Mapping CNN Onto Embedded FPGA", *IEEE TCAD* 37(1):35–47, 2018 | 10.1109/TCAD.2017.2705069 | miễn phí: people.eecs.berkeley.edu/~alanmi/publications/other/tcad18_angeleye.pdf | ★★★ |
| N4 | Y. Yu, C. Wu, T. Zhao, K. Wang, L. He, "OPU: An FPGA-Based Overlay Processor for Convolutional Neural Networks", *IEEE TVLSI* 28(1):35–47, 2020 | tra DOI trên IEEE Xplore | luận án UCLA (miễn phí): escholarship.org/uc/item/2z05w2q6 | ★★★ |
| N5 | T. Moreau và cs., "A Hardware–Software Blueprint for Flexible Deep Learning Specialization" (VTA), *IEEE Micro* 39(5):8–16, 2019 | 10.1109/MM.2019.2928962 | miễn phí: arXiv 1807.04188 | ★★ |
| N6 | H. Genc và cs., "Gemmini: Enabling Systematic Deep-Learning Architecture Evaluation via Full-Stack Integration", *DAC* 2021 | arXiv 1911.09925 | miễn phí | ★ |
| N7 | "Instruction Driven Cross-layer CNN Accelerator for Fast Detection on FPGA", *ACM TRETS*, 2018 | 10.1145/3283452 | không rõ → pidantuan | ★ |
| N8 | Shao và cs., "A Configurable Accelerator for CNN-Based Remote Sensing Object Detection on FPGAs", *IET Computers & Digital Techniques*, 2024 | 10.1049/2024/4415342 | miễn phí (Wiley) | ★ |
| N9 | Y. Chen và cs., "An Instruction Set Architecture for Machine Learning", *ACM TOCS*, 2019 (bản mở rộng của Cambricon, ISCA 2016) | 10.1145/3331469 | kiểm trên ACM DL | ★★ (phần phản biện) |

### B3. Khảo sát: dùng khi viết phần tổng quan

| # | Tài liệu | Định danh | Đọc | Ưu tiên |
|---|---|---|---|---|
| N10 | S. I. Venieris, A. Kouris, C.-S. Bouganis, "Toolflows for Mapping Convolutional Neural Networks on FPGAs: A Survey and Future Directions", *ACM CSUR* 51(3):56, 2018 | 10.1145/3186332 | miễn phí: arXiv 1803.05900 | ★★★ |
| N11 | K. Guo và cs., "A Survey of FPGA-Based Neural Network Accelerator" | arXiv 1712.08934 | miễn phí | ★★ |

### B4. Bối cảnh FPGA nhỏ, gần đây

| # | Tài liệu | Định danh | Đọc | Ưu tiên |
|---|---|---|---|---|
| N12 | "A Parameterizable Convolution Accelerator for Embedded Deep Learning Applications" (2026) | arXiv 2602.04044 | miễn phí | ★★ |
| N13 | "TinyCNN: A Tiny Modular CNN Accelerator for Embedded FPGA" | arXiv 1911.06777 | miễn phí | ★ |
| N14 | K. Majumder, U. Bondhugula, "A Flexible FPGA Accelerator for Convolutional Neural Networks" | arXiv 1912.07284 | miễn phí | ★ |

## C. Tài liệu phần cứng / công cụ

| Tài liệu | Link |
|---|---|
| Tang Nano 1K (thông số, thạch anh 27 MHz) | wiki.sipeed.com/hardware/en/tang/Tang-Nano-1K/Nano-1k.html |
| Bảng so sánh Tang Nano 1K/4K/9K, debugger | en.wiki.sipeed.com/hardware/en/tang/Tang-Nano-9K/Nano-9K.html |
| Gowin GW1NZ datasheet DS841 | mouser.com/datasheet/2/1033/DS841E-3051816.pdf |
| Gowin EDA Education có bản macOS (11/2024) | gowinsemi.com/en/about/detail/latest_news/91/ |
| Apicula (bitstream mã nguồn mở cho Gowin) | github.com/yosysHQ/apicula |
| openFPGALoader, board `tangnano1k` | trabucayre.github.io/openFPGALoader/vendors/gowin.html |

## D. Khi Thầy cho tải: danh sách xin qua pidantuan

Quy trình theo video 9 của Thầy: IEEE Xplore → lọc Journal → lấy DOI → đăng yêu cầu trên pidantuan.

1. T1 MINA, `10.1109/TCSI.2025.3553837`
2. T5 RV-SCNN, `10.1109/TCAD.2024.3472293`
3. N7 Cross-layer, `10.1145/3283452`. Trước khi xin, kiểm xem ACM DL có cho đọc miễn phí không.

Các bài còn lại đọc bản miễn phí ở trên, không tốn point.
