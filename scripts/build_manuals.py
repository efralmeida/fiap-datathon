"""Generate the local PDF manuals consumed by the RAG pipeline."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANUALS = ROOT / "documents" / "manuals"

ROTEADOR_PAGES = [
    [
        "Manual do roteador residencial",
        "Procedimento para reiniciar o roteador",
        "Para reiniciar o roteador, desconecte o cabo de energia da tomada.",
        "Aguarde 30 segundos.",
        "Conecte o cabo novamente e aguarde as luzes de energia e internet.",
        "A estabilizacao pode levar ate 3 minutos.",
        "Nao pressione o botao de reset: ele restaura a configuracao de fabrica.",
        "To restart the router, unplug the power cable, wait 30 seconds,",
        "and plug it back in. Do not press the reset button.",
    ],
    [
        "Roteador sem conexao com a internet",
        "Se o roteador nao conecta a internet, confira o cabo na porta WAN.",
        "Confirme se a luz de internet esta acesa.",
        "Reinicie o roteador pelo procedimento de desconectar a energia.",
        "Se a luz permanecer apagada apos 3 minutos, registre indisponibilidade.",
        "Informe apenas o horario aproximado e o numero do contrato.",
        "If the router does not connect to the internet, check the WAN cable",
        "and restart the router before replacing the equipment.",
    ],
    [
        "Senha da rede Wi-Fi",
        "A senha do Wi-Fi esta na etiqueta inferior, no campo Wireless Key.",
        "Para alterar a senha, abra http://192.168.0.1 no navegador.",
        "Entre com o usuario admin e a senha impressa na etiqueta do aparelho.",
        "Em Rede sem fio, grave uma nova senha com pelo menos 8 caracteres.",
        "Salve e reconecte os dispositivos a rede Wi-Fi.",
        "The Wi-Fi password is printed on the router label as Wireless Key.",
    ],
]

INDISPONIBILIDADE_PAGES = [
    [
        "Manual de indisponibilidade e manutencao",
        "Em indisponibilidade, consulte o status no portal do provedor.",
        "Anote o horario de inicio e se a luz de internet esta vermelha.",
        "A manutencao programada e publicada com 24 horas de antecedencia.",
        "Nao troque o equipamento antes de confirmar o status do servico.",
        "Nao envie CPF, telefone ou e-mail; use somente o numero do contrato.",
        "For a service outage, check the provider portal and record the start time.",
    ],
]


def _escape(text: str) -> str:
    encoded = text.encode("cp1252", errors="replace")
    parts: list[str] = []
    for value in encoded:
        character = bytes([value]).decode("cp1252")
        if character in "\\()":
            parts.append("\\" + character)
        elif 32 <= value <= 126:
            parts.append(character)
        else:
            parts.append(f"\\{value:03o}")
    return "".join(parts)


def build_pdf(pages: list[list[str]]) -> bytes:
    """Build a small text PDF using the standard Helvetica font."""
    objects: dict[int, bytes] = {
        3: (
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica "
            b"/Encoding /WinAnsiEncoding >>"
        )
    }
    page_ids: list[int] = []
    next_id = 4
    for lines in pages:
        content_id = next_id
        page_id = next_id + 1
        next_id += 2
        commands = ["BT", "/F1 12 Tf", "72 740 Td"]
        for index, line in enumerate(lines):
            if index:
                commands.append("0 -18 Td")
            commands.append(f"({_escape(line)}) Tj")
        commands.append("ET")
        stream = "\n".join(commands).encode("latin-1")
        objects[content_id] = (
            f"<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream"
        )
        objects[page_id] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {content_id} 0 R /Resources << /Font << /F1 3 0 R >> >> >>"
        ).encode("latin-1")
        page_ids.append(page_id)

    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)
    objects[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[2] = (
        f"<< /Type /Pages /Count {len(page_ids)} /Kids [{kids}] >>".encode("latin-1")
    )

    header = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"
    chunks = [header]
    offsets = [0]
    for object_id in range(1, next_id):
        offsets.append(sum(len(chunk) for chunk in chunks))
        body = objects[object_id]
        chunks.append(f"{object_id} 0 obj\n".encode("latin-1") + body + b"\nendobj\n")
    xref_at = sum(len(chunk) for chunk in chunks)
    xref = [f"xref\n0 {next_id}\n".encode("latin-1"), b"0000000000 65535 f \n"]
    xref.extend(f"{offset:010d} 00000 n \n".encode("latin-1") for offset in offsets[1:])
    trailer = (
        f"trailer\n<< /Size {next_id} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n"
    ).encode("latin-1")
    return b"".join(chunks + xref + [trailer])


def main() -> None:
    MANUALS.mkdir(parents=True, exist_ok=True)
    files = {
        "manual_roteador.pdf": ROTEADOR_PAGES,
        "manual_indisponibilidade.pdf": INDISPONIBILIDADE_PAGES,
    }
    for name, pages in files.items():
        destination = MANUALS / name
        destination.write_bytes(build_pdf(pages))
        print(destination)


if __name__ == "__main__":
    main()
