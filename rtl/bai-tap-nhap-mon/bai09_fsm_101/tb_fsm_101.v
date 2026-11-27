// ============================================================
// tb_fsm_101.v — Testbench tự kiểm tra cho Bài 9
// ============================================================
// Mô hình tham chiếu KHÔNG dùng trạng thái: chỉ nhớ 3 bit gần nhất (cửa sổ
// trượt) và hỏi "có bằng 101 không". Cách nghĩ khác hẳn FSM nên bắt được lỗi
// chuyển trạng thái.
//  1. Chuỗi mẫu 1 0 1 0 1 1 0 1 0 0 1 0 1: đếm tay được 4 lần "101" (có chồng lấn).
//  2. 500 bit ngẫu nhiên (seed cố định).
// Kiểm cả THỜI ĐIỂM: Mealy so ngay trong chu kỳ (trước cạnh lên),
//                    Moore so sau cạnh lên (trễ 1 chu kỳ).
// Thêm: reset giữa chừng phải xoá "trí nhớ" của FSM.
// ============================================================

`timescale 1ns / 1ps
`default_nettype none

module tb_fsm_101;

    reg  clk = 0, rst = 1, x = 0;
    wire y_moore, y_mealy;

    fsm_101_moore u_moore (.clk(clk), .rst(rst), .x(x), .y(y_moore));
    fsm_101_mealy u_mealy (.clk(clk), .rst(rst), .x(x), .y(y_mealy));
    always #5 clk = ~clk;

    reg  [2:0] cua_so;        // 3 bit gần nhất đã được FSM nhận (cập nhật ở cạnh lên)
    integer    so_bit;        // số bit đã nhận từ lần reset gần nhất
    integer so_sai = 0, so_ca = 0, dem_moore = 0, dem_mealy = 0, dem_md = 0, n, seed = 101;

    task gui;                 // gửi 1 bit và kiểm cả hai FSM
        input b;
        input in_ra;
        reg md_mealy, md_moore, ym;
        begin
            @(negedge clk); x = b; #1;
            // Mealy: tính cả bit đang có mặt
            md_mealy = (so_bit >= 2) && ({cua_so[1:0], b} == 3'b101);
            so_ca = so_ca + 1;
            if (y_mealy !== md_mealy) begin
                so_sai = so_sai + 1; $display("  FAIL Mealy bit %0d", so_bit);
            end
            if (y_mealy) dem_mealy = dem_mealy + 1;
            ym = y_mealy;          // giữ lại giá trị đo được trước cạnh lên để in

            @(posedge clk);
            cua_so = {cua_so[1:0], b};
            so_bit = so_bit + 1;
            #1;
            // Moore: nhìn 3 bit ĐÃ nhận
            md_moore = (so_bit >= 3) && (cua_so == 3'b101);
            if (md_moore) dem_md = dem_md + 1;
            so_ca = so_ca + 1;
            if (y_moore !== md_moore) begin
                so_sai = so_sai + 1; $display("  FAIL Moore bit %0d", so_bit);
            end
            if (y_moore) dem_moore = dem_moore + 1;
            if (in_ra) $display("  bit %2d: x=%b | Mealy y=%b (trước cạnh) | Moore y=%b (sau cạnh)",
                                so_bit, b, ym, y_moore);
        end
    endtask

    localparam [12:0] MAU = 13'b1010110100101;   // gửi từ bit cao xuống
    integer k;

    initial begin
        $dumpfile("song.vcd");
        $dumpvars(0, tb_fsm_101);
        cua_so = 0; so_bit = 0;
        @(negedge clk); @(negedge clk); rst = 0;

        $display("== 1. Chuỗi mẫu 1010110100101 ==");
        for (k = 12; k >= 0; k = k - 1) gui(MAU[k], 1);
        $display("  Moore đếm %0d lần, Mealy đếm %0d lần (đếm tay: 4)", dem_moore, dem_mealy);
        so_ca = so_ca + 1;
        if (dem_moore != 4 || dem_mealy != 4) so_sai = so_sai + 1;

        $display("== Reset giữa chừng: gửi 1 0, reset, rồi gửi 1 → KHÔNG được báo ==");
        gui(1, 0); gui(0, 0);
        @(negedge clk); rst = 1; @(negedge clk); rst = 0;
        cua_so = 0; so_bit = 0;
        gui(1, 1);

        @(negedge clk); $dumpoff;
        $display("== 2. 500 bit ngẫu nhiên (seed %0d) ==", seed);
        dem_moore = 0; dem_mealy = 0; dem_md = 0;
        for (n = 0; n < 500; n = n + 1) gui($random(seed), 0);
        $display("  tham chiếu %0d lần, Moore %0d, Mealy %0d", dem_md, dem_moore, dem_mealy);

        if (so_sai == 0) $display("KẾT QUẢ: PASS %0d/%0d kiểm tra", so_ca, so_ca);
        else             $display("KẾT QUẢ: FAIL %0d/%0d kiểm tra", so_sai, so_ca);
        $finish;
    end

endmodule

`default_nettype wire
