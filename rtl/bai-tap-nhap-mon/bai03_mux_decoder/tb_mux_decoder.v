// ============================================================
// tb_mux_decoder.v — Testbench tự kiểm tra cho Bài 3
// ============================================================
// MUX 4:1   : vét cạn 4 bit d × 2 bit sel = 64 tổ hợp.
//             Đáp án theo ĐỊNH NGHĨA: "y là bit thứ sel của d" → d >> sel, lấy bit 0.
//             (không chép lại khối case của mạch)
// Decoder 2:4: vét cạn en × a = 8 tổ hợp, so với bảng viết tay.
// Thêm 1 phép thử tính chất: khi en = 1 thì y luôn có ĐÚNG MỘT bit 1 (one-hot).
// ============================================================

`timescale 1ns / 1ps
`default_nettype none

module tb_mux_decoder;

    // ---- MUX ----
    reg  [3:0] d;
    reg  [1:0] sel;
    wire       y_mux;
    mux4to1 u_mux (.d(d), .sel(sel), .y(y_mux));

    // ---- Decoder ----
    reg        en;
    reg  [1:0] a;
    wire [3:0] y_dec;
    decoder2to4 u_dec (.en(en), .a(a), .y(y_dec));

    // Bảng decoder viết tay, chỉ số = {en, a}
    reg [3:0] DEC_MD [0:7];

    integer i, so_sai_mux, so_sai_dec, so_bit;
    reg     md;

    initial begin
        DEC_MD[0] = 4'b0000; DEC_MD[1] = 4'b0000;   // en = 0: tắt hết
        DEC_MD[2] = 4'b0000; DEC_MD[3] = 4'b0000;
        DEC_MD[4] = 4'b0001; DEC_MD[5] = 4'b0010;   // en = 1: one-hot
        DEC_MD[6] = 4'b0100; DEC_MD[7] = 4'b1000;

        $dumpfile("song.vcd");
        $dumpvars(0, tb_mux_decoder);
        so_sai_mux = 0; so_sai_dec = 0;
        en = 0; a = 0;

        // ---- 1. MUX: vét cạn 64 tổ hợp, chỉ in vài dòng đại diện ----
        $display("== MUX 4:1: vét cạn 64 tổ hợp (d, sel) ==");
        for (i = 0; i < 64; i = i + 1) begin
            {d, sel} = i[5:0];
            #5;
            md = (d >> sel) & 1'b1;
            if (y_mux !== md) begin
                so_sai_mux = so_sai_mux + 1;
                $display("  FAIL d=%b sel=%0d y=%b mong đợi %b", d, sel, y_mux, md);
            end
            if (d == 4'b1010)
                $display("  d=%b sel=%0d -> y=%b (mong đợi %b)", d, sel, y_mux, md);
        end
        $display("MUX: %0d/64 PASS", 64 - so_sai_mux);

        // ---- 2. Decoder: vét cạn 8 tổ hợp ----
        $display("== Decoder 2:4 ==");
        $display(" en a  | y    | mong đợi | kết quả");
        for (i = 0; i < 8; i = i + 1) begin
            {en, a} = i[2:0];
            #10;
            so_bit = y_dec[0] + y_dec[1] + y_dec[2] + y_dec[3];
            $display("  %b %0d  | %b | %b     | %s", en, a, y_dec, DEC_MD[i],
                     (y_dec === DEC_MD[i]) ? "PASS" : "FAIL");
            if (y_dec !== DEC_MD[i]) so_sai_dec = so_sai_dec + 1;
            // tính chất one-hot
            if (en && so_bit != 1) begin
                so_sai_dec = so_sai_dec + 1;
                $display("  FAIL one-hot: en=1 mà có %0d bit 1", so_bit);
            end
        end
        $display("Decoder: %0d/8 PASS", 8 - so_sai_dec);

        if (so_sai_mux + so_sai_dec == 0) $display("KẾT QUẢ: PASS 72/72 (MUX 64 + decoder 8)");
        else $display("KẾT QUẢ: FAIL (MUX sai %0d, decoder sai %0d)", so_sai_mux, so_sai_dec);
        $finish;
    end

endmodule

`default_nettype wire
