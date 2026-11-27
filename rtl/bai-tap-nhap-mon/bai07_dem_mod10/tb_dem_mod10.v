// ============================================================
// tb_dem_mod10.v — Testbench tự kiểm tra cho Bài 7
// ============================================================
// (a) Bộ đếm: 40 chu kỳ, en có lúc tắt; so q, tc với mô hình
//     q_md = (q_md + 1) mod 10 viết bằng số nguyên. Đếm số lần quay vòng.
// (b) Bộ chia: chạy 2 bản N = 10 và N = 4 (kiểm luôn tham số hoá).
//     ĐO chứ không nhìn: khoảng cách giữa 2 tick, chu kỳ và thời gian mức 1
//     của clk_out, tính bằng số chu kỳ clk.
// ============================================================

`timescale 1ns / 1ps
`default_nettype none

module tb_dem_mod10;

    reg clk = 0, rst = 1, en = 0;
    always #5 clk = ~clk;

    wire [3:0] q;
    wire       tc;
    dem_mod10 u_dem (.clk(clk), .rst(rst), .en(en), .q(q), .tc(tc));

    wire tick10, clk10, tick4, clk4;
    chia_xung #(.N(10)) u_c10 (.clk(clk), .rst(rst), .tick(tick10), .clk_out(clk10));
    chia_xung #(.N(4))  u_c4  (.clk(clk), .rst(rst), .tick(tick4),  .clk_out(clk4));

    integer so_sai = 0, so_ca = 0, n, q_md = 0, so_vong = 0;

    // ---------------- (a) bộ đếm ----------------
    initial begin
        $dumpfile("song.vcd");
        $dumpvars(0, tb_dem_mod10);
        @(negedge clk); @(negedge clk); rst = 0;

        $display("== (a) Đếm modulo-10 ==");
        for (n = 0; n < 40; n = n + 1) begin
            @(negedge clk);
            en = !(n >= 12 && n < 15);       // tắt en 3 chu kỳ: q phải đứng yên
            #1;
            // tc là tổ hợp: kiểm ngay trong chu kỳ hiện tại
            so_ca = so_ca + 1;
            if (tc !== (en && q_md == 9)) begin
                so_sai = so_sai + 1; $display("  FAIL tc=%b q=%0d en=%b", tc, q, en);
            end
            @(posedge clk);
            if (en) begin
                if (q_md == 9) so_vong = so_vong + 1;
                q_md = (q_md + 1) % 10;
            end
            #1;
            so_ca = so_ca + 1;
            if (q !== q_md) begin
                so_sai = so_sai + 1; $display("  FAIL chu kỳ %0d: q=%0d mong đợi %0d", n, q, q_md);
            end
            if (n < 16) begin if (en) $write("%0d ", q); else $write("%0d(giữ) ", q); end
        end
        $display("...");
        $display("  37 chu kỳ có en → quay vòng %0d lần, q cuối = %0d (mong đợi 3 lần, 7)", so_vong, q);
        so_ca = so_ca + 1;
        if (so_vong != 3 || q !== 7) so_sai = so_sai + 1;
    end

    // ---------------- (b) bộ chia: đo ----------------
    integer t_tick10 = -1, kc10 = 0, sai10 = 0, so_tick10 = 0;
    integer t_len10 = -1, t_xuong10 = -1, chu_ky10 = 0, muc1_10 = 0;
    integer t_tick4 = -1, kc4 = 0, sai4 = 0, so_tick4 = 0, t_len4 = -1, chu_ky4 = 0;
    integer chu_ky_clk = 0;

    always @(posedge clk) chu_ky_clk = chu_ky_clk + 1;   // đồng hồ đo, đơn vị chu kỳ clk

    always @(posedge tick10) begin
        if (t_tick10 >= 0 && chu_ky_clk - t_tick10 != 10) sai10 = sai10 + 1;
        t_tick10 = chu_ky_clk; so_tick10 = so_tick10 + 1;
    end
    always @(posedge clk10) begin
        if (t_len10 >= 0) chu_ky10 = chu_ky_clk - t_len10;
        t_len10 = chu_ky_clk;
    end
    always @(negedge clk10) if (t_len10 >= 0) muc1_10 = chu_ky_clk - t_len10;

    always @(posedge tick4) begin
        if (t_tick4 >= 0 && chu_ky_clk - t_tick4 != 4) sai4 = sai4 + 1;
        t_tick4 = chu_ky_clk; so_tick4 = so_tick4 + 1;
    end
    always @(posedge clk4) begin
        if (t_len4 >= 0) chu_ky4 = chu_ky_clk - t_len4;
        t_len4 = chu_ky_clk;
    end

    initial begin
        #(10 * 50);
        $display("== (b) Chia xung (đo sau 50 chu kỳ clk) ==");
        $display("  N=10: %0d tick, khoảng cách sai %0d lần; clk_out chu kỳ %0d, mức 1 %0d (mong đợi 10, 5)",
                 so_tick10, sai10, chu_ky10, muc1_10);
        $display("  N=4 : %0d tick, khoảng cách sai %0d lần; clk_out chu kỳ %0d (mong đợi 4)",
                 so_tick4, sai4, chu_ky4);
        so_ca = so_ca + 4;
        if (sai10 != 0 || so_tick10 < 3) so_sai = so_sai + 1;
        if (chu_ky10 != 10 || muc1_10 != 5) so_sai = so_sai + 1;
        if (sai4 != 0 || so_tick4 < 9) so_sai = so_sai + 1;
        if (chu_ky4 != 4) so_sai = so_sai + 1;

        if (so_sai == 0) $display("KẾT QUẢ: PASS %0d/%0d kiểm tra", so_ca, so_ca);
        else             $display("KẾT QUẢ: FAIL %0d/%0d kiểm tra", so_sai, so_ca);
        $finish;
    end

endmodule

`default_nettype wire
