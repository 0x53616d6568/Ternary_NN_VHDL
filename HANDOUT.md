# Update handout — Nexys 3 build, timing closure and deployment

**Target:** Digilent Nexys 3, Spartan-6 **XC6SLX16-2-CSG324**
**Toolchain:** Xilinx ISE 14.7 (XST → ngdbuild → map → par → trce → bitgen)
**Clock:** 100 MHz (`clk100`, pin V10)
**Status:** timing closed, bitstream generated, **programmed and running on the board**

This handout records the changes that made the design fit and meet timing, the
measured results, and how to rebuild, program and drive it.

---

## 1. Summary

The committed RTL did not fit the LX16: it used 98% of the LUTs and missed
100 MHz by a wide margin (13.7 ns / 72.8 MHz, 6,004 failing endpoints). Five
targeted changes brought it to **65% LUTs and 102.4 MHz with zero timing
errors**, and the resulting bitstream was loaded onto the board over JTAG.

| Metric | Before | After |
|---|---|---|
| Minimum period | 13.744 ns (72.8 MHz) | **9.769 ns (102.4 MHz)** |
| Timing errors | 6,004 | **0** |
| Slice LUTs | 8,956 / 9,112 (98%) | **5,930 / 9,112 (65%)** |
| Occupied slices | 2,145 / 2,278 (94%) | **1,912 / 2,278 (83%)** |
| Slice registers | — | 1,831 / 18,224 (10%) |
| Block RAM (RAMB16) | 0 | **4 / 32 (12%)** |
| DSP48A1 | 10 / 32 | 10 / 32 (31%) |
| Bonded IOBs | — | 14 / 232 (6%) |
| Bitstream | none | **`build/Nexys3Top.bit` (464 KB)** |

---

## 2. What changed in the RTL

### 2.1 `TernaryMacEngine.vhd` — `BIASES` moved from generic to port

VHDL generics cannot carry a direction (`in`), so the original
`BIASES : in std_logic_vector(...)` inside the `generic` clause was a parse
error in XST. `BIASES` is now a **port** with a default, and every instantiation
(`NumberRecognition`, `tb_TernaryMacEngine`) passes it in the port map.

### 2.2 `NumberRecognition.vhd` — W1 table declared as an array, mapped to BRAM

The weight ROM was a flat `W1_PACKED_INIT` constant sliced with a dynamic
part-select:

```vhdl
w_data <= W1_PACKED_INIT(a*64+63 downto a*64);
```

XST cannot infer block RAM from a dynamic part-select on a flat vector, so it
built a 784:1 LUT multiplexer. That ROM was both the area problem (98% LUTs)
and the critical path (~19 ns). The table is now an explicit
`w1_array_t (0 to 783)` constant (`W1_ARRAY`, built by `unpack_w1`), indexed by
the address register. XST infers a **1024×64 ROM using 4 RAMB16**, and the LUT
count drops from 98% to 65%.

### 2.3 `WalshHadamard.vhd` — registered read port

The rotation's lane-bank read was combinational, which put the distributed-RAM
address decode on the MAC engine's `index → x_value → accumulator` path
(13.8 ns). The read is now registered (`rd_data_reg`); the engine presents the
lookahead address one cycle early to compensate, so the activation and weight
still arrive together.

### 2.4 `TernaryMacEngine.vhd` — `x_addr` lookahead

`x_addr` now uses the same one-cycle-ahead address (`addr_sel`) as
`w_read_addr`, matching the registered activation read. Without this the
activation would lag the weight by one cycle and the accumulation would be
misaligned.

### 2.5 `DenseLayer.vhd` — operand and weight-row pipeline stage

The output layer fed the MAC accumulators straight into the DSP48, and selected
each weight with a 32:1 mux from the `W2` constant:

- `A → input mux → DSP48 → 32-bit adder → Y` was 14.1 ns (72 MHz)
- `index_reg → weight mux → DSP48 B → adder → Y` was 11.1 ns (90 MHz)

A pipeline stage now captures `input_reg`, `index_reg`, `valid_reg` and the
whole `weight_reg` row for the current input. Only the DSP48 and adder remain
on the clock-to-clock path. Latency grows from `N_INPUTS + 1` to
`N_INPUTS + 2` cycles, which the controller absorbs because it already waits on
`dense_done`.

### 2.6 `tb_TernaryMacEngine.vhd`

Updated for the `BIASES` port move. Testbenches are not part of the
synthesised design.

---

## 3. Timing progression

| Stage | Minimum period | Timing errors | LUTs |
|---|---|---|---|
| Baseline (flat `W1_PACKED_INIT`) | 13.744 ns | 6,004 | 98% |
| + W1 array → BRAM | ≈13.8 ns | 4,313 | 66% |
| + registered Walsh–Hadamard read | 11.117 ns | 159 | ≈66% |
| + DenseLayer weight-row register | **9.769 ns** | **0** | 65% |

Final worst path: `classifier/rotation/rd_data_reg → MAC accumulator`
(`acc_q_26`), 9.769 ns — 2.4% margin at 100 MHz.

---

## 4. Bitstream and programming

### 4.1 Artifacts

| File | Purpose | Status |
|---|---|---|
| `build/Nexys3Top.bit` | JTAG / SRAM configuration | **verified — programmed successfully** |
| `build/Nexys3Top.mcs` | SPI flash image | generated, **not yet written/verified** |
| `build/program_jtag.cmd` | iMPACT batch script | verified |

### 4.2 Cable driver

The Nexys 3's programming port is a **Digilent** JTAG device
(`1443:0007`), not a plain FTDI chip. Neither iMPACT nor libftdi can drive it
without Digilent's runtime, so the driver bundled with ISE was installed:

```bash
cd /opt/Xilinx/14.7/ISE_DS/ISE/bin/lin64/digilent
sudo ./install_digilent.sh /opt/Xilinx/14.7/ISE_DS/ISE
```

This installs the Adept Runtime 2.13.1, the FTDI D2XX driver and the
`libCseDigilent` Xilinx plugin. The standalone Adept `.deb` route, the
`djtgcfg` verification steps and the USB-UART notes are in
**[`digilent-adept-install.md`](digilent-adept-install.md)**.

A udev rule grants non-root access:

```udev
# /etc/udev/rules.d/99-digilent-nexys3.rules
SUBSYSTEM=="usb", ATTR{idVendor}=="1443", ATTR{idProduct}=="0007", MODE="0660", GROUP="plugdev", TAG+="uaccess"
SUBSYSTEM=="usb", ATTR{idVendor}=="0403", ATTR{idProduct}=="6001", MODE="0660", GROUP="plugdev", TAG+="uaccess"
SUBSYSTEM=="usb", ATTR{idVendor}=="0403", ATTR{idProduct}=="6010", MODE="0660", GROUP="plugdev", TAG+="uaccess"
```

iMPACT then reports:

```
Digilent Plugin: found 1 device(s)
opening device: "Nexys3", SN:...
Manufacturer's ID = Xilinx xc6slx16, Version : 4
```

### 4.3 Program

```bash
export XILINXD_LICENSE_FILE=/path/to/Xilinx.lic
source /opt/Xilinx/14.7/ISE_DS/settings64.sh
cd build
impact -batch program_jtag.cmd
```

`program_jtag.cmd` intentionally uses `program -p 1` **without** `-e -v`.
Adding `-v` makes iMPACT look for an optional `Nexys3Top.msk` mask file and
abort with an error even though the bitstream loaded.

Verified result: exit 0, CRC error 0, IDCODE error 0, DCM locked 1,
boundary-scan chain validated.

> SRAM configuration is volatile. Re-run the command after every power cycle,
> or write the `.mcs` to SPI flash (flow not yet verified).

---

## 5. Host GUI

`python/digit_console.py` needs `torch` for the live network preview. A venv was
created that inherits the system `numpy`, `pyserial`, `Pillow` and `tkinter`:

```bash
python3 -m venv --without-pip --system-site-packages /home/x/ternary-venv
/home/x/ternary-venv/bin/python /tmp/get-pip.py
/home/x/ternary-venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Installed: `torch 2.15.0+cpu`, `torchvision 0.29.2+cpu`.

Launch:

```bash
cd /home/x/TERN_NN/Ternary_NN_VHDL
./run_gui.sh --model model/mnist_h32mild.pt
```

The **USB UART** port must be connected with a second cable. `ftdi_sio` then
creates `/dev/ttyUSB0`; in the GUI use **Rescan → Connect**. If access is
denied: `sudo usermod -aG dialout $USER`, then log out and back in.

---

## 6. ISE project cleanup (outside this repository)

The Project Navigator file lives at `/home/x/TERN_NN/Ternary/Ternary.xise`. It
was corrected so that:

- the six `tb_*.vhd` files belong only to **Behavioral Simulation**, not
  Implementation;
- the simulation compile order puts all RTL first (1–17) and testbenches last
  (18–23);
- **Implementation Top** is `Architecture|Nexys3Top|structural` with instance
  path `/Nexys3Top` (it previously pointed at `/tb_Nexys3Top/dut`).

The file is not tracked here because it uses paths relative to its own
directory.

---

## 7. Known limitations / next steps

- **SPI flash:** `Nexys3Top.mcs` is generated but the SPI write flow has not
  been exercised. The board currently runs from SRAM only.
- **UART:** not yet tested on hardware; the USB UART cable was not connected
  when this handout was written.
- **Simulation:** `tb_WalshHadamard.vhd` still assumes the old combinational
  read port and needs one cycle of registration added. It is not part of the
  synthesised design.
- **Margin:** 9.769 ns leaves ~2.4% timing margin at 100 MHz. Further logic
  changes should re-run `trce`.

---

## 8. Files changed

```
rtl/DenseLayer.vhd            pipeline stage: input/weight/index registers
rtl/NumberRecognition.vhd     W1_ARRAY → BRAM; BIASES port map
rtl/TernaryMacEngine.vhd      BIASES generic → port; x_addr lookahead
rtl/WalshHadamard.vhd         registered read port
rtl/tb_TernaryMacEngine.vhd   BIASES port map
run_gui.sh                    new: launch GUI from the torch venv
build/Nexys3Top.bit           verified JTAG bitstream
build/Nexys3Top.mcs           generated SPI flash image (unverified)
build/program_jtag.cmd        iMPACT batch script
HANDOUT.md                    this document
```

---

## 9. Reproduce the build

```bash
export XILINXD_LICENSE_FILE=/path/to/Xilinx.lic
source /opt/Xilinx/14.7/ISE_DS/settings64.sh

cd build
xst      -intstyle ise -ifn Nexys3Top.xst -ofn Nexys3Top.syr
ngdbuild -intstyle ise -dd _ngo -nt timestamp \
         -uc ../constraints/Nexys3Top.ucf -p xc6slx16-2-csg324 \
         Nexys3Top.ngc Nexys3Top.ngd
map      -intstyle ise -p xc6slx16-2-csg324 -w -ol high \
         -o Nexys3Top_map.ncd Nexys3Top.ngd Nexys3Top.pcf
par      -w -intstyle ise -ol high Nexys3Top_map.ncd Nexys3Top.ncd Nexys3Top.pcf
trce     -v 20 -intstyle ise -o Nexys3Top.twr Nexys3Top.ncd Nexys3Top.pcf
bitgen   -intstyle ise -w Nexys3Top.ncd
```

The project file list and top level are also described in
`scripts/ise_build.tcl`.
