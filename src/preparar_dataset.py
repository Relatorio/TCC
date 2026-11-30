# preparar_dataset.py
# Achata o DeepPCB em uma pasta plana preservando o ID do par.
#
# Convenção no disco (observada):
#   XXXXX_temp.jpg  -> template (sem defeito)
#   XXXXX_test.jpg  -> defect   (com defeito)
#
# Este script gera:
#   template_XXXXX.jpg
#   defect_XXXXX.jpg
# de forma que o GroupShuffleSplit em run_ga.py agrupe
# template_X e defect_X no mesmo conjunto (evitando data leakage).
#
# Uso:
#   python preparar_dataset.py --input ./DeepPCB/PCBData/ --output ./dataset_flat/

import argparse
import os
import shutil


def achatar_deeppcb(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    n_template = 0
    n_defect = 0
    n_skipped = 0

    for root, dirs, files in os.walk(input_dir):
        for f in files:
            if not f.endswith('.jpg'):
                continue

            src = os.path.join(root, f)

            #Detecta os dois sufixos
            if f.endswith('_temp.jpg'):
                pair_id = f[:-len('_temp.jpg')]
                dst_name = f"template_{pair_id}.jpg"
                tipo = 'template'
            elif f.endswith('_test.jpg'):
                pair_id = f[:-len('_test.jpg')]
                dst_name = f"defect_{pair_id}.jpg"
                tipo = 'defect'
            else:
                # Arquivo .jpg sem sufixo reconhecido: ignorar
                n_skipped += 1
                continue

            if not pair_id:
                print(f"[skip] Nome sem pair_id identificável: {f}")
                n_skipped += 1
                continue

            dst = os.path.join(output_dir, dst_name)
            if os.path.exists(dst):
                n_skipped += 1
                continue

            shutil.copy(src, dst)
            if tipo == 'defect':
                n_defect += 1
            else:
                n_template += 1

    # -------------------------------------------------------------------------
    # Diagnóstico de pareamento
    # -------------------------------------------------------------------------
    all_files = os.listdir(output_dir)
    templates_ids = set(f[len('template_'):-len('.jpg')]
                        for f in all_files if f.startswith('template_') and f.endswith('.jpg'))
    defects_ids = set(f[len('defect_'):-len('.jpg')]
                      for f in all_files if f.startswith('defect_') and f.endswith('.jpg'))

    pares_completos = templates_ids & defects_ids
    apenas_template = templates_ids - defects_ids
    apenas_defect = defects_ids - templates_ids

    print(f"\n{'=' * 60}")
    print(f"RESUMO DA PREPARAÇÃO DO DATASET")
    print(f"{'=' * 60}")
    print(f"  Templates copiados: {n_template}")
    print(f"  Defeitos copiados:  {n_defect}")
    print(f"  Arquivos pulados:   {n_skipped}")
    print(f"  Total:              {n_template + n_defect}")
    print()
    print(f"  PAREAMENTO (para GroupShuffleSplit):")
    print(f"    Pares completos (template + defect): {len(pares_completos)}")
    print(f"    Apenas template:                     {len(apenas_template)}")
    print(f"    Apenas defect:                       {len(apenas_defect)}")
    if apenas_template:
        exemplos = sorted(apenas_template)[:5]
        print(f"    Exemplos template sem par: {exemplos}")
    if apenas_defect:
        exemplos = sorted(apenas_defect)[:5]
        print(f"    Exemplos defect sem par:   {exemplos}")
    print(f"{'=' * 60}")

    if len(pares_completos) == 0:
        print("\n[ERRO] Nenhum par completo. O GroupShuffleSplit não funcionará.")
        print("       Verifique os sufixos dos arquivos no DeepPCB original.")
    elif len(apenas_template) > 0 or len(apenas_defect) > 0:
        print(f"\n[NOTA] {len(apenas_template) + len(apenas_defect)} arquivo(s) sem par.")
        print("       Serão tratados como grupos individuais pelo GroupShuffleSplit.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, default='./DeepPCB/PCBData/')
    parser.add_argument('--output', type=str, default='./dataset_flat/')
    args = parser.parse_args()
    achatar_deeppcb(args.input, args.output)