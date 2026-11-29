# Digilent Adept Driver Install Guide — Nexys 3 on Ubuntu

> **Board note:** the Nexys 3's onboard JTAG enumerates as **`1443:0007`**
> ("Digilent Development board JTAG"), not `0403:6014`. The udev rule below
> covers both. On this machine the Adept runtime bundled with ISE 14.7 was used
> and verified — see **Verified alternative** at the end.

## Prerequisites

- Ubuntu 64-bit
- Digilent Adept **Runtime** `.deb` (e.g. `digilent.adept.runtime_2.30.1_amd64.deb`)
- Digilent Adept **Utilities** `.deb` (e.g. `digilent.adept.utilities_2.4.1_amd64.deb`)
- Download both from: <https://digilent.com/reference/software/adept/start> (Linux section)

## Step 1 — Stop `unattended-upgrades` (if dpkg lock is held)

```bash
sudo pkill -9 unattended-upgr
```

## Step 2 — Install both packages

```bash
sudo dpkg -i ~/Downloads/digilent.adept.runtime_*.deb ~/Downloads/digilent.adept.utilities_*.deb
sudo apt -f install
```

## Step 3 — Add udev rule for the JTAG cable

```bash
sudo tee /etc/udev/rules.d/99-digilent.rules << 'EOF'
# Digilent FTDI-based JTAG (e.g. JTAG-HS2 / HS3)
SUBSYSTEM=="usb", ATTRS{idVendor}=="0403", ATTRS{idProduct}=="6014", MODE="0666"
# Nexys 3 onboard JTAG (Digilent VID/PID)
SUBSYSTEM=="usb", ATTRS{idVendor}=="1443", ATTRS{idProduct}=="0007", MODE="0666"
EOF
```

Reload rules:

```bash
sudo udevadm control --reload-rules
sudo udevadm trigger
```

## Step 4 — Verify installation

```bash
djtgcfg --version
```

Expected: `Digilent JTAG Config Utility v2.x.x`

## Step 5 — Connect the board & test

Plug in the Nexys 3 JTAG USB cable.

Confirm USB detection:

```bash
lsusb | grep -E "0403|1443"
```

Expected on the Nexys 3: `1443:0007 Digilent Development board JTAG`.

Enumerate JTAG devices:

```bash
djtgcfg enum
```

Expected: `Device: Nexys3`

## Step 6 — Use in ISE

Open ISE Design Suite → Xilinx Tools → iMPACT.

The board should appear as **Digilent USB Cable → Nexys3**. Program your `.bit`
file via iMPACT.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `dpkg: frontend lock` | `sudo pkill -9 unattended-upgr`, then retry |
| `djtgcfg: command not found` | Utilities `.deb` not installed — install it |
| `lsusb` shows nothing | Cable/USB port issue — try another port or cable |
| `djtgcfg enum` empty but `lsusb` works | udev rule missing — re-run Step 3 |
| iMPACT can't see board | Run `sudo /opt/Xilinx/14.7/ISE_DS/ISE/bin/lin64/impact` to confirm it's a permissions issue |

## FTDI USB-UART (Serial Port)

No driver install needed — `ftdi_sio` is built into the kernel.

```bash
# Plug in the USB-UART cable, then:
dmesg | grep FTDI
# Use /dev/ttyUSB0

# If permission denied:
sudo usermod -aG dialout $USER
# (log out / in after)
```

---

## Verified alternative — Adept runtime bundled with ISE

ISE 14.7 ships a complete Digilent driver set, so the standalone `.deb` files
are not strictly required. This is the path that was installed and verified on
this machine:

```bash
cd /opt/Xilinx/14.7/ISE_DS/ISE/bin/lin64/digilent
sudo ./install_digilent.sh /opt/Xilinx/14.7/ISE_DS/ISE
```

This installs:

- Adept Runtime 2.13.1 into `/usr/local/lib64/digilent/adept`
- FTDI D2XX driver (`libftd2xx`)
- the `libCseDigilent` plugin, which lets **iMPACT** drive Digilent cables

Because the standalone Utilities package is not part of the ISE bundle, there is
no `djtgcfg`; programming is done through iMPACT instead:

```bash
export XILINXD_LICENSE_FILE=/path/to/Xilinx.lic
source /opt/Xilinx/14.7/ISE_DS/settings64.sh
cd build
impact -batch program_jtag.cmd
```

iMPACT then reports:

```
INFO:iMPACT - Digilent Plugin: found 1 device(s).
INFO:iMPACT - Digilent Plugin: opening device: "Nexys3", SN:...
INFO:iMPACT - Digilent Plugin: Product Name: Nexys3
'0': Manufacturer's ID = Xilinx xc6slx16, Version : 4
```

See `HANDOUT.md` §4 for the full programming and verification record.
