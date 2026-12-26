# Private update server

`starbound_server.updates` gives the people you choose new versions of the game. It is a small web server that needs only
Python 3.10 or newer (nothing to install) and this project's folder. The game updates itself on Windows, when it was
installed with the installer; other copies only say that there is a new version.

## Setting it up

1. From the project folder, start it:

   ```sh
   python -m starbound_server.updates
   ```

   It makes the folder `StarboundUpdates` in your home folder, with a key in it, and prints the **players' link**, such as
   `http://192.168.1.20:47611/#Xq3...`.
2. Put the update installer, `StarboundHorizonsRemastered-<version>-windows-update.exe`, in that folder. It is one of the
   files of each release and Windows build (`packaging/README.md`).
3. Give your players the link. They paste it once in **Settings → Updates** and choose **Check for updates**.

For each later version, put its installer in the folder too. The server needs no restart; it always offers the highest
version. For a note to the players, add a text file with the same name ending in `.txt`.

Games look for updates when they start. The title screen then shows **Update to ...**: the game downloads the installer,
checks it, closes, updates itself and starts again. Saves, settings and the high-resolution textures stay. (If a version
changes those textures, serve its `-windows-setup.exe` instead, which has them: about 1.9 GB.)

The first version with this screen is 1.12.0: players need to install that one by hand.

## Where players reach it

* **At home:** the printed link works in your own network. Windows may ask whether Python may use the network: allow it for
  private networks.
* **Over the internet:** forward TCP port 47611 on your router to the computer, or run the server on a VPS, and make the link with
  the address players use: `--address play.example.org` (or your public IP address).
* **A VPN such as Tailscale or WireGuard** needs no open port: use the computer's address there with `--address`.
* **HTTPS:** put a reverse proxy such as Caddy in front, start the server with `--host 127.0.0.1` and
  `--address https://play.example.org`.

| Option | Default | Meaning |
| --- | --- | --- |
| `--folder` | `StarboundUpdates` in your home folder | Installers, notes and `key.txt`. |
| `--host`, `--port` | `0.0.0.0`, `47611` | Where to listen. |
| `--address` | this computer's | The address in the printed link. |
| `--new-key` | | Make a new key. The old link stops working for everyone. |

## How private it is

* Without the link the server answers nothing but "no". The key in it is never sent: games prove they have it by signing
  their requests (HMAC-SHA256), and a captured request works for an hour at most.
* The server's answers are signed with the same key and name the installer's SHA-256, so somebody on the way can't slip in
  another program. Over plain HTTP they can see what is downloaded, though; HTTPS or a VPN prevents that.
* **An update is a program that runs on your players' computers**, and everyone with the link has the same key. Somebody who
  has the link and controls a player's network could pretend to be your server. Only share it with people you trust, and use
  `--new-key` when it gets out.
