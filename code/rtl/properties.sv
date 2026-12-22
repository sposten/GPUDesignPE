module arbiter_props (input logic clk, rst, input logic [3:0] ready);
    logic [3:0] grant;
    warp_arbiter dut (.clk, .rst, .ready, .grant);
    always @(posedge clk) if (!rst) begin
        assert ((grant & (grant - 4'd1)) == 0);     // never two warps at once
        assert ((grant & ~ready) == 0);             // never a warp that isn't ready
        assert ((grant != 0) == (ready != 0));      // never idle while someone waits
    end
endmodule
