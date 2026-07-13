# -*- coding: utf-8 -*-
"""Motor de recomendações de políticas públicas para combate à evasão escolar.

Este módulo é o diferencial central do Educa.ai: a partir dos fatores de
risco identificados pelo modelo preditivo, sugere intervenções baseadas em
evidências — programas reais do MEC, UNICEF, INEP e outras referências da
política educacional brasileira.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd


# ---------------------------------------------------------------------------
# Dataclass de recomendação
# ---------------------------------------------------------------------------

@dataclass
class Recommendation:
    """Representa uma recomendação de política pública ou intervenção."""

    titulo: str
    descricao: str
    nivel_atuacao: str          # "escola", "municipio", "estado", "federal"
    prazo: str                  # "curto", "medio", "longo"
    impacto_estimado: float     # Redução estimada no risco de evasão (0‑1)
    evidencia: str              # Referência / evidência
    categoria: str              # "pedagogica", "social", "infraestrutura", "economica"
    publico_alvo: str           # Descrição do público‑alvo


# ---------------------------------------------------------------------------
# Banco de políticas — mapeamento fator → lista de recomendações
# ---------------------------------------------------------------------------

POLICY_DATABASE: dict[str, list[Recommendation]] = {

    # ── a) Distorção idade‑série ──────────────────────────────────────────
    "distorcao_idade_serie": [
        Recommendation(
            titulo="Programas de Aceleração de Aprendizagem",
            descricao=(
                "Implantação de turmas de aceleração que condensam até dois anos letivos "
                "em um, utilizando material didático específico e metodologias ativas. "
                "O programa permite que alunos com defasagem idade‑série alcancem a "
                "série adequada em menor tempo, reduzindo a desmotivação causada pela "
                "convivência com colegas significativamente mais novos."
            ),
            nivel_atuacao="estado",
            prazo="medio",
            impacto_estimado=0.25,
            evidencia=(
                "MEC/INEP — Censo Escolar 2022: municípios que adotaram programas de "
                "aceleração reduziram a distorção idade‑série em até 30%. Referência: "
                "Relatório 'Trajetórias de Sucesso Escolar' (UNICEF, 2021)."
            ),
            categoria="pedagogica",
            publico_alvo="Alunos com 2 ou mais anos de defasagem idade‑série",
        ),
        Recommendation(
            titulo="EJA Integrado ao Ensino Médio",
            descricao=(
                "Oferta de Educação de Jovens e Adultos integrada à formação técnica "
                "profissional, permitindo que estudantes com grande distorção concluam "
                "o Ensino Médio em formato flexível. A integração com cursos "
                "profissionalizantes aumenta a atratividade e a taxa de permanência, "
                "pois o aluno vislumbra inserção imediata no mercado de trabalho."
            ),
            nivel_atuacao="estado",
            prazo="medio",
            impacto_estimado=0.20,
            evidencia=(
                "Pesquisa Nacional por Amostra de Domicílios Contínua (PNAD‑C, IBGE 2023): "
                "jovens matriculados em EJA integrado apresentaram taxa de conclusão 18% "
                "superior à EJA convencional. MEC — Programa Brasil Profissionalizado."
            ),
            categoria="pedagogica",
            publico_alvo="Alunos com 18 anos ou mais e grande distorção idade‑série",
        ),
        Recommendation(
            titulo="Programa de Correção de Fluxo",
            descricao=(
                "Estratégia pedagógica que combina avaliação diagnóstica, reagrupamento "
                "de alunos por nível de aprendizagem e acompanhamento individualizado. "
                "Professores recebem formação específica para atuar com turmas de "
                "correção de fluxo, usando materiais estruturados que permitem avanço "
                "progressivo e certificação ao final de cada módulo."
            ),
            nivel_atuacao="municipio",
            prazo="medio",
            impacto_estimado=0.22,
            evidencia=(
                "INEP — Indicadores Educacionais 2022: redes municipais com programas "
                "de correção de fluxo apresentaram queda de 25% na taxa de distorção "
                "em três anos. Referência: 'Políticas de Correção de Fluxo no Brasil' "
                "(Fundação Lemann, 2020)."
            ),
            categoria="pedagogica",
            publico_alvo="Alunos do Ensino Médio com distorção idade‑série",
        ),
        Recommendation(
            titulo="Avaliação Diagnóstica Individualizada",
            descricao=(
                "Aplicação periódica de avaliações diagnósticas para mapear as "
                "defasagens de aprendizagem de cada aluno, gerando um plano de "
                "intervenção personalizado. A avaliação cobre Língua Portuguesa e "
                "Matemática e é acompanhada de devolutivas pedagógicas para "
                "professores e famílias."
            ),
            nivel_atuacao="escola",
            prazo="curto",
            impacto_estimado=0.12,
            evidencia=(
                "SAEB/INEP 2021: escolas que aplicaram diagnósticos bimestrais "
                "registraram ganho médio de 15 pontos na escala de proficiência. "
                "Experiência do Programa Aprendizagem na Idade Certa (PAIC/Ceará)."
            ),
            categoria="pedagogica",
            publico_alvo="Todos os alunos, com foco em defasagem de aprendizagem",
        ),
    ],

    # ── b) Histórico de reprovações ───────────────────────────────────────
    "historico_reprovacoes": [
        Recommendation(
            titulo="Recuperação Contínua e Paralela",
            descricao=(
                "Instituição de horários dedicados à recuperação de conteúdos ao longo "
                "de todo o ano letivo, não apenas ao final do período. Professores "
                "identificam alunos com dificuldade em avaliações parciais e oferecem "
                "atividades diferenciadas no contraturno, evitando o acúmulo de "
                "defasagens que leva à reprovação."
            ),
            nivel_atuacao="escola",
            prazo="curto",
            impacto_estimado=0.18,
            evidencia=(
                "Resolução CNE/CEB nº 7/2010: orienta a oferta obrigatória de "
                "recuperação paralela. Dados do INEP (2022) mostram que escolas com "
                "recuperação contínua reduziram reprovações em 20%."
            ),
            categoria="pedagogica",
            publico_alvo="Alunos com rendimento abaixo da média em avaliações parciais",
        ),
        Recommendation(
            titulo="Tutoria e Mentoria entre Pares",
            descricao=(
                "Programa no qual alunos com bom desempenho acadêmico atuam como "
                "tutores de colegas com dificuldades, sob supervisão docente. A mentoria "
                "cria vínculos de pertencimento e corresponsabilidade, melhorando tanto "
                "o desempenho do mentorado quanto as habilidades socioemocionais do "
                "mentor. Sessões semanais de 1‑2 horas no contraturno."
            ),
            nivel_atuacao="escola",
            prazo="curto",
            impacto_estimado=0.14,
            evidencia=(
                "Estudo 'Peer Tutoring in Brazilian Secondary Schools' (Revista "
                "Brasileira de Educação, 2019): tutoria entre pares aumentou a taxa "
                "de aprovação em 12 pontos percentuais. Experiência do Instituto "
                "Unibanco — Projeto Jovem de Futuro."
            ),
            categoria="pedagogica",
            publico_alvo="Alunos com histórico de reprovação e seus colegas mentores",
        ),
        Recommendation(
            titulo="Plano de Desenvolvimento Individual (PDI)",
            descricao=(
                "Elaboração de um plano pedagógico individualizado para cada aluno em "
                "situação de risco, contendo metas de aprendizagem, estratégias "
                "diferenciadas e cronograma de acompanhamento. O PDI é construído em "
                "conjunto com o aluno, a família e a equipe pedagógica, promovendo "
                "corresponsabilização e acompanhamento contínuo."
            ),
            nivel_atuacao="escola",
            prazo="curto",
            impacto_estimado=0.16,
            evidencia=(
                "LDB Art. 24, inciso V: prevê a possibilidade de avanço e "
                "reclassificação. Pesquisa da Fundação Carlos Chagas (2020): PDIs "
                "reduziram a retenção em 22% nas escolas participantes."
            ),
            categoria="pedagogica",
            publico_alvo="Alunos com duas ou mais reprovações em seu histórico",
        ),
        Recommendation(
            titulo="Conselho de Classe Participativo",
            descricao=(
                "Reestruturação dos conselhos de classe para incluir a participação de "
                "representantes estudantis e familiares, transformando a reunião em um "
                "espaço de análise coletiva e definição de estratégias de apoio. "
                "A abordagem evita que o conselho se limite a ratificar reprovações e "
                "passa a propor intervenções concretas antes do final do bimestre."
            ),
            nivel_atuacao="escola",
            prazo="curto",
            impacto_estimado=0.10,
            evidencia=(
                "Experiência da Rede Estadual de Educação do Ceará (SEDUC‑CE): "
                "conselhos participativos contribuíram para redução de 15% na taxa de "
                "reprovação entre 2018 e 2021. Referência: Cadernos de Pesquisa FCC."
            ),
            categoria="pedagogica",
            publico_alvo="Comunidade escolar (alunos, famílias, professores, gestão)",
        ),
    ],

    # ── c) Escola rural ───────────────────────────────────────────────────
    "localizacao_rural": [
        Recommendation(
            titulo="Programa Nacional de Transporte Escolar (PNATE)",
            descricao=(
                "Fortalecimento e ampliação do PNATE para garantir transporte escolar "
                "gratuito e de qualidade a todos os alunos de áreas rurais. Inclui "
                "renovação da frota, melhoria das estradas vicinais e monitoramento "
                "via GPS para assegurar regularidade. O acesso ao transporte é "
                "determinante para a frequência de alunos rurais."
            ),
            nivel_atuacao="municipio",
            prazo="medio",
            impacto_estimado=0.28,
            evidencia=(
                "FNDE — Relatório de Gestão 2022: o PNATE atendeu 4,7 milhões de "
                "estudantes. Pesquisa UNICEF (2021) aponta que a falta de transporte "
                "é o principal motivo de abandono escolar em áreas rurais (32% dos casos)."
            ),
            categoria="infraestrutura",
            publico_alvo="Alunos residentes em áreas rurais sem acesso a transporte",
        ),
        Recommendation(
            titulo="Escola de Tempo Integral em Áreas Rurais",
            descricao=(
                "Implantação de escolas de tempo integral adaptadas à realidade rural, "
                "com oferta de alimentação completa, atividades pedagógicas "
                "diversificadas e espaços para convivência. O modelo integral reduz a "
                "necessidade de o aluno trabalhar na lavoura no contraturno e oferece "
                "acompanhamento pedagógico mais próximo."
            ),
            nivel_atuacao="estado",
            prazo="longo",
            impacto_estimado=0.22,
            evidencia=(
                "MEC — Programa Escola em Tempo Integral (Lei 14.640/2023): meta de "
                "ampliação de 1 milhão de matrículas integrais até 2026. Estudo do "
                "Insper (2022): escolas integrais reduzem evasão em até 25%."
            ),
            categoria="infraestrutura",
            publico_alvo="Alunos de escolas rurais em municípios com alta evasão",
        ),
        Recommendation(
            titulo="Nucleação Escolar com Qualidade",
            descricao=(
                "Reorganização da rede escolar rural por meio de nucleação — reunindo "
                "alunos de escolas isoladas com poucos estudantes em escolas‑polo "
                "melhor equipadas. A nucleação deve ser acompanhada de transporte "
                "adequado, infraestrutura escolar e formação de professores para "
                "turmas multisseriadas."
            ),
            nivel_atuacao="municipio",
            prazo="longo",
            impacto_estimado=0.18,
            evidencia=(
                "CNE/CEB — Diretrizes Operacionais para a Educação do Campo "
                "(Resolução nº 2/2008). Pesquisa INEP (2021): escolas nucleadas com "
                "transporte adequado apresentaram Ideb 0,8 ponto superior às isoladas."
            ),
            categoria="infraestrutura",
            publico_alvo="Alunos de comunidades rurais com escolas isoladas de pequeno porte",
        ),
        Recommendation(
            titulo="Tecnologia Educacional para Escolas Rurais",
            descricao=(
                "Disponibilização de conectividade (satélite ou fibra óptica), "
                "dispositivos (tablets/chromebooks) e plataformas de aprendizagem "
                "adaptativa para escolas rurais. Inclui formação docente em tecnologias "
                "educacionais e criação de conteúdos digitais contextualizados à "
                "realidade do campo."
            ),
            nivel_atuacao="federal",
            prazo="medio",
            impacto_estimado=0.15,
            evidencia=(
                "Programa de Inovação Educação Conectada (MEC, 2023): meta de "
                "conectar 100% das escolas públicas até 2026. CETIC.br — Pesquisa "
                "TIC Educação 2022: apenas 34% das escolas rurais possuem internet "
                "adequada para uso pedagógico."
            ),
            categoria="infraestrutura",
            publico_alvo="Alunos e professores de escolas rurais sem acesso à internet",
        ),
    ],

    # ── d) Situação de abandono anterior ──────────────────────────────────
    "situacao_abandono": [
        Recommendation(
            titulo="Busca Ativa Escolar (UNICEF)",
            descricao=(
                "Implementação da estratégia de Busca Ativa Escolar, desenvolvida pelo "
                "UNICEF em parceria com o CONASEMS, que utiliza agentes comunitários e "
                "equipes intersetoriais (saúde, assistência social, educação) para "
                "identificar crianças e adolescentes fora da escola e promover seu "
                "retorno. O sistema inclui plataforma digital para gestão dos casos."
            ),
            nivel_atuacao="municipio",
            prazo="curto",
            impacto_estimado=0.30,
            evidencia=(
                "UNICEF Brasil — Relatório Busca Ativa Escolar 2023: mais de 1,2 "
                "milhão de crianças e adolescentes foram (re)matriculados desde 2017. "
                "Adotado em mais de 3.500 municípios brasileiros."
            ),
            categoria="social",
            publico_alvo="Alunos que abandonaram a escola ou estão em situação de infrequência",
        ),
        Recommendation(
            titulo="Condicionalidades do Bolsa Família / Auxílio Brasil",
            descricao=(
                "Monitoramento e acompanhamento rigoroso das condicionalidades "
                "educacionais do programa Bolsa Família (frequência escolar mínima de "
                "75% para beneficiários de 6 a 17 anos). Inclui articulação entre "
                "secretarias de educação e CRAS para acompanhamento das famílias em "
                "descumprimento, oferecendo suporte antes de aplicar sanções."
            ),
            nivel_atuacao="municipio",
            prazo="curto",
            impacto_estimado=0.20,
            evidencia=(
                "MDS/SAGI — Avaliação de Impacto do Bolsa Família na Educação (2022): "
                "o programa reduziu a taxa de abandono em 36% entre beneficiários. "
                "Condicionalidades registraram frequência média de 89%."
            ),
            categoria="economica",
            publico_alvo="Alunos beneficiários do Bolsa Família em risco de abandono",
        ),
        Recommendation(
            titulo="FICAI — Ficha de Comunicação do Aluno Infrequente",
            descricao=(
                "Adoção sistematizada da FICAI como instrumento de comunicação entre "
                "escola, Conselho Tutelar e Ministério Público. Quando um aluno atinge "
                "5 faltas consecutivas ou 25% de faltas no mês, a escola preenche a "
                "ficha e aciona a rede de proteção, garantindo intervenção rápida antes "
                "que a infrequência se consolide em abandono."
            ),
            nivel_atuacao="escola",
            prazo="curto",
            impacto_estimado=0.15,
            evidencia=(
                "Experiência do Rio Grande do Sul: a FICAI é utilizada desde 1997 e "
                "foi ampliada para versão digital (e‑FICAI). Dados da SEDUC‑RS (2021): "
                "municípios com FICAI ativa reduziram abandono em 18%."
            ),
            categoria="social",
            publico_alvo="Alunos com padrão de infrequência escolar",
        ),
        Recommendation(
            titulo="Programa Escola Aberta",
            descricao=(
                "Abertura das escolas nos finais de semana para atividades culturais, "
                "esportivas e de formação profissional destinadas à comunidade. O "
                "programa fortalece o vínculo entre escola e território, tornando o "
                "espaço escolar um local de referência positiva e pertencimento para "
                "jovens em risco de abandono."
            ),
            nivel_atuacao="escola",
            prazo="curto",
            impacto_estimado=0.10,
            evidencia=(
                "MEC — Programa Escola Aberta (2004‑2015): pesquisa de avaliação "
                "revelou redução de 12% na evasão em escolas participantes. UNESCO "
                "— 'Abrindo Espaços' (2008): melhoria nos indicadores de violência "
                "e convivência escolar."
            ),
            categoria="social",
            publico_alvo="Jovens e comunidade do entorno de escolas em áreas vulneráveis",
        ),
    ],

    # ── e) Situação de reprovação anterior ────────────────────────────────
    "situacao_reprovado": [
        Recommendation(
            titulo="Reforço Escolar Sistemático",
            descricao=(
                "Oferta de aulas de reforço em Língua Portuguesa e Matemática no "
                "contraturno, com grupos reduzidos (máximo 15 alunos) e professores "
                "capacitados em metodologias de recuperação. O reforço é planejado a "
                "partir dos resultados das avaliações diagnósticas e foca nas "
                "habilidades essenciais para progressão na série."
            ),
            nivel_atuacao="escola",
            prazo="curto",
            impacto_estimado=0.18,
            evidencia=(
                "Programa Mais Educação (MEC): escolas participantes registraram "
                "aumento médio de 10% na taxa de aprovação. Dados do SAEB 2021: "
                "alunos que participaram de reforço sistemático tiveram ganho de "
                "20 pontos na escala de proficiência."
            ),
            categoria="pedagogica",
            publico_alvo="Alunos reprovados no ano anterior ou com rendimento crítico",
        ),
        Recommendation(
            titulo="Avaliação Formativa Contínua",
            descricao=(
                "Substituição da ênfase em provas pontuais por um sistema de avaliação "
                "formativa contínua, no qual o professor utiliza múltiplos instrumentos "
                "(portfólios, rubricas, autoavaliação, projetos) para acompanhar a "
                "aprendizagem ao longo de todo o bimestre. Permite intervenção imediata "
                "quando dificuldades são detectadas."
            ),
            nivel_atuacao="escola",
            prazo="curto",
            impacto_estimado=0.14,
            evidencia=(
                "BNCC (2018): orienta a adoção de avaliação formativa como prática "
                "pedagógica. Estudo da OCDE — 'Synergies for Better Learning' (2013): "
                "países que adotaram avaliação formativa reduziram repetência em 15‑20%."
            ),
            categoria="pedagogica",
            publico_alvo="Todos os alunos, com foco nos que apresentam baixo rendimento",
        ),
        Recommendation(
            titulo="Programa de Nivelamento",
            descricao=(
                "Oferta de módulos intensivos de nivelamento nas primeiras semanas do "
                "ano letivo para alunos que iniciam a série com defasagens de conteúdo "
                "do ano anterior. Os módulos são organizados por habilidade e permitem "
                "que o aluno avance no ritmo próprio, com avaliações de saída que "
                "certificam a superação da lacuna."
            ),
            nivel_atuacao="escola",
            prazo="curto",
            impacto_estimado=0.15,
            evidencia=(
                "Experiência da Rede Estadual de Pernambuco — Programa de Nivelamento "
                "(2019): turmas de nivelamento apresentaram taxa de aprovação 28% "
                "superior em relação ao grupo controle. Referência: SEDUC‑PE, Relatório "
                "Anual 2020."
            ),
            categoria="pedagogica",
            publico_alvo="Alunos que iniciam o ano letivo com defasagens de conteúdo",
        ),
        Recommendation(
            titulo="Formação Continuada de Professores",
            descricao=(
                "Investimento em formação continuada docente focada em estratégias de "
                "ensino diferenciado, gestão de sala de aula diversificada e avaliação "
                "inclusiva. Inclui comunidades de prática, coaching pedagógico e acesso "
                "a plataformas de formação online. Professores capacitados conseguem "
                "identificar e apoiar alunos em risco de reprovação mais cedo."
            ),
            nivel_atuacao="estado",
            prazo="medio",
            impacto_estimado=0.12,
            evidencia=(
                "PNE — Meta 16: formar 50% dos professores em nível de pós‑graduação. "
                "Pesquisa da Fundação Victor Civita (2018): professores que participaram "
                "de formação continuada apresentaram 23% menos alunos reprovados."
            ),
            categoria="pedagogica",
            publico_alvo="Professores do Ensino Médio da rede pública",
        ),
    ],

    # ── f) Faixa etária 18‑19 e 20+ ──────────────────────────────────────
    "faixa_18_19": [
        Recommendation(
            titulo="EJA Flexível",
            descricao=(
                "Modalidade de Educação de Jovens e Adultos com horários flexíveis "
                "(noturno, fins de semana, semipresencial), adequada à realidade de "
                "jovens que trabalham. Inclui módulos por disciplina com certificação "
                "parcial, permitindo que o aluno avance conforme sua disponibilidade "
                "sem perder o que já conquistou."
            ),
            nivel_atuacao="estado",
            prazo="medio",
            impacto_estimado=0.20,
            evidencia=(
                "INEP — Sinopse Estatística da EJA 2022: a modalidade flexível "
                "registrou taxa de conclusão 22% superior à EJA presencial noturna "
                "convencional. Referência: Parecer CNE/CEB nº 11/2000."
            ),
            categoria="pedagogica",
            publico_alvo="Jovens de 18‑19 anos que trabalham e estudam simultaneamente",
        ),
        Recommendation(
            titulo="Articulação Ensino‑Trabalho",
            descricao=(
                "Criação de convênios entre escolas e empresas locais para oferta de "
                "estágios supervisionados e programas de aprendizagem que conciliem "
                "formação acadêmica e experiência profissional. A articulação garante "
                "que o jovem não precise escolher entre estudar e trabalhar."
            ),
            nivel_atuacao="municipio",
            prazo="medio",
            impacto_estimado=0.18,
            evidencia=(
                "Lei da Aprendizagem (Lei 10.097/2000): obriga empresas de médio e "
                "grande porte a contratar aprendizes. CIEE — Relatório 2022: jovens "
                "aprendizes apresentam taxa de permanência escolar 35% superior."
            ),
            categoria="economica",
            publico_alvo="Jovens de 18‑19 anos que precisam conciliar trabalho e estudo",
        ),
        Recommendation(
            titulo="PRONATEC / Cursos Profissionalizantes",
            descricao=(
                "Oferta de cursos técnicos profissionalizantes gratuitos integrados ou "
                "concomitantes ao Ensino Médio, por meio do PRONATEC ou parcerias com "
                "o Sistema S (SENAI, SENAC, SENAR). Os cursos aumentam a empregabilidade "
                "e dão sentido prático à formação escolar."
            ),
            nivel_atuacao="federal",
            prazo="medio",
            impacto_estimado=0.22,
            evidencia=(
                "MEC — PRONATEC: mais de 10 milhões de matrículas desde 2011. "
                "Avaliação de impacto (IPEA, 2020): egressos do PRONATEC têm "
                "rendimento 15% superior e taxa de desemprego 8% menor."
            ),
            categoria="economica",
            publico_alvo="Jovens com 18 anos ou mais em busca de formação profissional",
        ),
        Recommendation(
            titulo="Programa Jovem Aprendiz",
            descricao=(
                "Encaminhamento de alunos em situação de risco para o Programa Jovem "
                "Aprendiz, que combina formação teórica em instituição qualificada com "
                "prática profissional em empresa. O programa garante remuneração, FGTS, "
                "férias e vale‑transporte, incentivando a permanência na escola como "
                "requisito obrigatório para participação."
            ),
            nivel_atuacao="municipio",
            prazo="curto",
            impacto_estimado=0.20,
            evidencia=(
                "Lei da Aprendizagem (Lei 10.097/2000) e Decreto 9.579/2018. "
                "Dados do MTE (2022): 500 mil jovens aprendizes ativos no país, com "
                "exigência de matrícula e frequência escolar."
            ),
            categoria="economica",
            publico_alvo="Jovens de 14 a 24 anos, priorizando os em risco de evasão",
        ),
    ],

    "faixa_20_mais": [
        Recommendation(
            titulo="EJA Flexível (Adultos)",
            descricao=(
                "Modalidade de Educação de Jovens e Adultos com horários flexíveis "
                "(noturno, fins de semana, semipresencial), adaptada à rotina de adultos "
                "que retornam aos estudos. O formato modular com certificação parcial "
                "permite avanço no ritmo do aluno sem perder conquistas anteriores."
            ),
            nivel_atuacao="estado",
            prazo="medio",
            impacto_estimado=0.22,
            evidencia=(
                "INEP — Sinopse Estatística da EJA 2022. Parecer CNE/CEB nº 11/2000. "
                "Dados mostram que a flexibilização horária reduz abandono na EJA em 25%."
            ),
            categoria="pedagogica",
            publico_alvo="Adultos com 20 anos ou mais que retornam aos estudos",
        ),
        Recommendation(
            titulo="Articulação Ensino‑Trabalho (Adultos)",
            descricao=(
                "Parcerias escola‑empresa para oferta de programas de aprendizagem e "
                "estágios que respeitem a carga horária de adultos trabalhadores. "
                "Inclui reconhecimento de saberes e experiências profissionais como "
                "créditos acadêmicos, valorizando a trajetória do estudante."
            ),
            nivel_atuacao="municipio",
            prazo="medio",
            impacto_estimado=0.18,
            evidencia=(
                "Resolução CNE/CEB nº 3/2018: permite o aproveitamento de experiências "
                "extraescolares. CIEE — Relatório 2022 sobre articulação ensino‑trabalho."
            ),
            categoria="economica",
            publico_alvo="Adultos trabalhadores que buscam concluir o Ensino Médio",
        ),
        Recommendation(
            titulo="PRONATEC / Cursos Profissionalizantes (Adultos)",
            descricao=(
                "Acesso a cursos profissionalizantes gratuitos via PRONATEC e Sistema S, "
                "especialmente nas modalidades a distância e semipresencial. Cursos "
                "voltados às demandas do mercado local aumentam a motivação para "
                "conclusão dos estudos."
            ),
            nivel_atuacao="federal",
            prazo="medio",
            impacto_estimado=0.20,
            evidencia=(
                "MEC — PRONATEC: avaliação IPEA (2020) demonstra impacto positivo na "
                "empregabilidade e renda. Sistema S: mais de 2 mil unidades no país."
            ),
            categoria="economica",
            publico_alvo="Adultos com 20 anos ou mais interessados em qualificação profissional",
        ),
        Recommendation(
            titulo="Programa Jovem Aprendiz (até 24 anos)",
            descricao=(
                "Para jovens até 24 anos, encaminhamento ao Programa Jovem Aprendiz "
                "como incentivo econômico à permanência escolar. O programa combina "
                "teoria e prática profissional com garantia de direitos trabalhistas "
                "e exigência de frequência escolar mínima."
            ),
            nivel_atuacao="municipio",
            prazo="curto",
            impacto_estimado=0.18,
            evidencia=(
                "Lei 10.097/2000 e Decreto 9.579/2018. MTE (2022): exigência de "
                "matrícula escolar como pré‑requisito para contratação como aprendiz."
            ),
            categoria="economica",
            publico_alvo="Jovens de 20 a 24 anos que necessitam de renda e estudo simultâneos",
        ),
    ],

    # ── g) Dependência administrativa municipal ──────────────────────────
    "dependencia_municipal": [
        Recommendation(
            titulo="Fortalecimento do FUNDEB",
            descricao=(
                "Garantia da distribuição adequada dos recursos do FUNDEB (Fundo de "
                "Manutenção e Desenvolvimento da Educação Básica) para municípios com "
                "menor capacidade fiscal. O novo FUNDEB (EC 108/2020) amplia a "
                "complementação da União e vincula parte dos recursos a indicadores "
                "de redução de desigualdades educacionais."
            ),
            nivel_atuacao="federal",
            prazo="longo",
            impacto_estimado=0.15,
            evidencia=(
                "EC 108/2020 e Lei 14.113/2020: novo FUNDEB permanente com "
                "complementação VAAR, VAAF e VAAT. INEP (2022): municípios com "
                "maior investimento por aluno apresentam Ideb 0,6 ponto superior."
            ),
            categoria="economica",
            publico_alvo="Redes municipais de ensino com baixa capacidade de investimento",
        ),
        Recommendation(
            titulo="Assistência Técnica via PAR",
            descricao=(
                "Intensificação do apoio técnico do MEC aos municípios por meio do "
                "Plano de Ações Articuladas (PAR), que diagnostica necessidades e "
                "disponibiliza recursos para formação docente, material didático, "
                "infraestrutura e gestão. O PAR é o principal instrumento de "
                "colaboração federativa na educação."
            ),
            nivel_atuacao="federal",
            prazo="medio",
            impacto_estimado=0.12,
            evidencia=(
                "MEC — PAR: adesão de 5.570 municípios. Resolução FNDE nº 14/2023: "
                "regula a transferência de recursos via PAR. Municípios que implementaram "
                "ações do PAR tiveram avanço médio de 0,4 no Ideb (INEP, 2021)."
            ),
            categoria="pedagogica",
            publico_alvo="Gestores e equipes pedagógicas de redes municipais",
        ),
        Recommendation(
            titulo="Regime de Colaboração Estado‑Município",
            descricao=(
                "Formalização de arranjos de colaboração entre estado e município para "
                "compartilhamento de recursos, formação docente conjunta e gestão "
                "integrada da oferta educacional. Permite que municípios menores "
                "acessem expertise e infraestrutura da rede estadual."
            ),
            nivel_atuacao="estado",
            prazo="longo",
            impacto_estimado=0.14,
            evidencia=(
                "CF Art. 211 § 4º e PNE — Meta 20. Experiência dos Arranjos de "
                "Desenvolvimento da Educação (ADE): redes colaborativas apresentaram "
                "ganhos de 12% na taxa de aprovação (Todos Pela Educação, 2021)."
            ),
            categoria="pedagogica",
            publico_alvo="Redes municipais e estaduais de ensino em regime de colaboração",
        ),
        Recommendation(
            titulo="Programa Dinheiro Direto na Escola (PDDE)",
            descricao=(
                "Ampliação do PDDE para garantir autonomia financeira às escolas "
                "municipais, permitindo a aquisição de materiais, manutenção predial "
                "e pequenos investimentos decididos pelo conselho escolar. O recurso "
                "direto na escola agiliza a resolução de problemas e melhora as "
                "condições de ensino e aprendizagem."
            ),
            nivel_atuacao="federal",
            prazo="curto",
            impacto_estimado=0.10,
            evidencia=(
                "FNDE — PDDE: transferência direta a mais de 130 mil unidades "
                "executoras em 2022. Pesquisa INEP (2021): escolas que utilizaram "
                "integralmente o PDDE apresentaram melhores indicadores de "
                "infraestrutura e satisfação da comunidade."
            ),
            categoria="economica",
            publico_alvo="Escolas públicas municipais, especialmente as de menor porte",
        ),
    ],

    # ── h) Renda e Programas Sociais ─────────────────────────────────────
    "baixa_renda": [
        Recommendation(
            titulo="Programa Pé-de-Meia",
            descricao=(
                "Incentivo financeiro-educacional, na modalidade de poupança, destinado "
                "a promover a permanência e a conclusão escolar de estudantes matriculados "
                "no ensino médio público. Garante auxílio mensal e bônus por aprovação."
            ),
            nivel_atuacao="federal",
            prazo="curto",
            impacto_estimado=0.35,
            evidencia="MEC (2024): Programa desenhado para reduzir em até 40% a evasão no EM.",
            categoria="economica",
            publico_alvo="Estudantes de baixa renda inscritos no CadÚnico",
        ),
    ],

    # ── i) Trabalho na Adolescência ──────────────────────────────────────
    "trabalha_sim": [
        Recommendation(
            titulo="Jovem Aprendiz com Flexibilidade de Turnos",
            descricao=(
                "Articulação entre a escola e empresas locais para garantir que a carga "
                "horária de trabalho do jovem aprendiz não conflite com os estudos, "
                "oferecendo apoio pedagógico extra."
            ),
            nivel_atuacao="municipio",
            prazo="medio",
            impacto_estimado=0.25,
            evidencia="Estudos do IPEA mostram que o trabalho protegido previne o abandono definitivo.",
            categoria="economica",
            publico_alvo="Alunos que trabalham",
        ),
    ],

    # ── j) Conectividade ──────────────────────────────────────────────────
    "sem_internet": [
        Recommendation(
            titulo="Programa Educação Conectada (Distribuição de Chips)",
            descricao=(
                "Distribuição de chips com pacote de dados e tablets para estudantes "
                "sem acesso à internet em casa, viabilizando pesquisas e uso de "
                "plataformas digitais de ensino."
            ),
            nivel_atuacao="estado",
            prazo="curto",
            impacto_estimado=0.20,
            evidencia="FNDE/MEC (2021): Lei da Conectividade garantiu acesso durante e pós-pandemia.",
            categoria="infraestrutura",
            publico_alvo="Alunos sem acesso à internet",
        ),
    ],

    # ── k) Vulnerabilidades de Gênero e Raça ─────────────────────────────
    "vulnerabilidade_genero_raca": [
        Recommendation(
            titulo="Prevenção à Gravidez na Adolescência e Apoio à Maternidade",
            descricao=(
                "Ações intersetoriais com a Saúde (PSE) para educação sexual e "
                "garantia de creches/berçários nas escolas para mães adolescentes, "
                "principal causa de abandono entre meninas."
            ),
            nivel_atuacao="municipio",
            prazo="medio",
            impacto_estimado=0.28,
            evidencia="UNICEF e OPAS: Gravidez responde por cerca de 30% da evasão feminina.",
            categoria="social",
            publico_alvo="Adolescentes do sexo feminino",
        ),
        Recommendation(
            titulo="Educação Antirracista e Promoção da Equidade",
            descricao=(
                "Implementação rigorosa da Lei 10.639/03, formação de professores "
                "para uma cultura antirracista e combate direto à discriminação, "
                "que afasta jovens negros da escola."
            ),
            nivel_atuacao="escola",
            prazo="longo",
            impacto_estimado=0.15,
            evidencia="IBGE/PNAD: Jovens pretos e pardos têm risco 40% maior de evasão.",
            categoria="social",
            publico_alvo="Toda a comunidade escolar",
        ),
    ],
}


# ---------------------------------------------------------------------------
# Mapeamento interno: fatores do DataFrame de explicação → chaves da base
# ---------------------------------------------------------------------------

_FACTOR_KEY_MAP: dict[str, str] = {
    # Nomes que podem aparecer na coluna "fator" do explain_prediction
    "distorcao_idade_serie": "distorcao_idade_serie",
    "historico_reprovacoes": "historico_reprovacoes",
    # Localização
    "localizacao_escola_rural": "localizacao_rural",
    "localizacao_escola": "localizacao_rural",
    # Situação
    "situacao_final_2022_abandono": "situacao_abandono",
    "situacao_final_2022_reprovado": "situacao_reprovado",
    # Faixa etária
    "faixa_etaria_18_19": "faixa_18_19",
    "faixa_etaria_20_mais": "faixa_20_mais",
    # Dependência
    "dependencia_administrativa_municipal": "dependencia_municipal",
    # Novos
    "renda_per_capita_faixa_Ate 1/2 salario": "baixa_renda",
    "trabalha_Sim": "trabalha_sim",
    "acesso_internet_Nao": "sem_internet",
    "raca_cor_Preta": "vulnerabilidade_genero_raca",
    "raca_cor_Parda": "vulnerabilidade_genero_raca",
    "sexo_Feminino": "vulnerabilidade_genero_raca",
}


# ---------------------------------------------------------------------------
# Funções públicas
# ---------------------------------------------------------------------------

def get_recommendations(
    explanation_df: pd.DataFrame,
    student_data: pd.DataFrame,
) -> list[Recommendation]:
    """Gera recomendações personalizadas a partir da explicação do modelo.

    Analisa os fatores de risco presentes na explicação e no perfil do aluno,
    seleciona as políticas pertinentes e as ordena por impacto estimado
    (decrescente).

    Parameters
    ----------
    explanation_df : pd.DataFrame
        Saída de ``explain_prediction`` — colunas ``[fator, impacto, direcao]``.
    student_data : pd.DataFrame
        Linha (ou DataFrame de 1 linha) com os dados do aluno.

    Returns
    -------
    list[Recommendation]
        Lista de recomendações ordenadas por impacto estimado (maior primeiro).
    """
    matched_keys: set[str] = set()

    # 1. Fatores que aumentam risco conforme a explicação do modelo
    risk_factors = explanation_df[
        explanation_df["direcao"] == "aumenta risco"
    ]
    for _, row in risk_factors.iterrows():
        factor_name = str(row["fator"]).strip()
        mapped = _FACTOR_KEY_MAP.get(factor_name)
        if mapped:
            matched_keys.add(mapped)

    # 2. Análise direta do perfil do aluno (garante cobertura mesmo que o
    #    modelo não tenha destacado determinado fator)
    student = (
        student_data.iloc[0] if len(student_data) > 0 else pd.Series(dtype=object)
    )

    if (
        pd.notna(student.get("localizacao_escola"))
        and str(student.get("localizacao_escola")).strip().lower() == "rural"
    ):
        matched_keys.add("localizacao_rural")

    if pd.notna(student.get("situacao_final_2022")):
        sit = str(student["situacao_final_2022"]).strip().lower()
        if sit == "abandono":
            matched_keys.add("situacao_abandono")
        elif sit == "reprovado":
            matched_keys.add("situacao_reprovado")

    if pd.notna(student.get("faixa_etaria")):
        faixa = str(student["faixa_etaria"]).strip().lower()
        if faixa == "18_19":
            matched_keys.add("faixa_18_19")
        elif faixa == "20_mais":
            matched_keys.add("faixa_20_mais")

    if pd.notna(student.get("dependencia_administrativa")):
        dep = str(student["dependencia_administrativa"]).strip().lower()
        if dep == "municipal":
            matched_keys.add("dependencia_municipal")
            
    if pd.notna(student.get("renda_per_capita_faixa")):
        if "Ate 1/2" in str(student["renda_per_capita_faixa"]):
            matched_keys.add("baixa_renda")
            
    if pd.notna(student.get("trabalha")) and str(student["trabalha"]).strip().lower() == "sim":
        matched_keys.add("trabalha_sim")
        
    if pd.notna(student.get("acesso_internet")) and str(student["acesso_internet"]).strip().lower() == "nao":
        matched_keys.add("sem_internet")
        
    if pd.notna(student.get("sexo")) and str(student["sexo"]).strip().lower() == "feminino":
        matched_keys.add("vulnerabilidade_genero_raca")
        
    if pd.notna(student.get("raca_cor")):
        raca = str(student["raca_cor"]).strip().lower()
        if raca in ["preta", "parda", "indígena", "indigena"]:
            matched_keys.add("vulnerabilidade_genero_raca")

    # Coleta todas as recomendações
    results = []

    distorcao = pd.to_numeric(
        student.get("distorcao_idade_serie"), errors="coerce"
    )
    if pd.notna(distorcao) and distorcao >= 2:
        matched_keys.add("distorcao_idade_serie")

    reprovacoes = pd.to_numeric(
        student.get("historico_reprovacoes"), errors="coerce"
    )
    if pd.notna(reprovacoes) and reprovacoes >= 1:
        matched_keys.add("historico_reprovacoes")

    # 3. Coletar recomendações, evitando duplicatas (por título)
    seen_titles: set[str] = set()
    recommendations: list[Recommendation] = []

    for key in matched_keys:
        for rec in POLICY_DATABASE.get(key, []):
            if rec.titulo not in seen_titles:
                # Filtro contextual: não recomendar transporte rural p/ urbano
                if "rural" in rec.titulo.lower() or "pnate" in rec.titulo.lower():
                    loc = str(
                        student.get("localizacao_escola", "")
                    ).strip().lower()
                    if loc != "rural":
                        continue
                seen_titles.add(rec.titulo)
                recommendations.append(rec)

    # 4. Ordenar por impacto estimado (decrescente)
    recommendations.sort(key=lambda r: r.impacto_estimado, reverse=True)

    return recommendations


def get_all_policies() -> list[Recommendation]:
    """Retorna o catálogo completo de todas as políticas disponíveis.

    As políticas são ordenadas por categoria (alfabética) e, dentro de cada
    categoria, por impacto estimado (decrescente).

    Returns
    -------
    list[Recommendation]
        Lista completa de recomendações.
    """
    seen_titles: set[str] = set()
    all_policies: list[Recommendation] = []

    for policies in POLICY_DATABASE.values():
        for policy in policies:
            if policy.titulo not in seen_titles:
                seen_titles.add(policy.titulo)
                all_policies.append(policy)

    all_policies.sort(key=lambda r: (r.categoria, -r.impacto_estimado))
    return all_policies


def filter_policies(
    policies: list[Recommendation],
    nivel: Optional[str] = None,
    prazo: Optional[str] = None,
    categoria: Optional[str] = None,
) -> list[Recommendation]:
    """Filtra o catálogo de políticas pelos critérios informados.

    Parameters
    ----------
    policies : list[Recommendation]
        Lista de recomendações a filtrar (ex.: saída de ``get_all_policies``).
    nivel : str, optional
        Nível de atuação: ``"escola"``, ``"municipio"``, ``"estado"`` ou
        ``"federal"``.
    prazo : str, optional
        Prazo de implementação: ``"curto"``, ``"medio"`` ou ``"longo"``.
    categoria : str, optional
        Categoria: ``"pedagogica"``, ``"social"``, ``"infraestrutura"`` ou
        ``"economica"``.

    Returns
    -------
    list[Recommendation]
        Lista filtrada de recomendações.
    """
    filtered = list(policies)

    if nivel is not None:
        filtered = [p for p in filtered if p.nivel_atuacao == nivel]

    if prazo is not None:
        filtered = [p for p in filtered if p.prazo == prazo]

    if categoria is not None:
        filtered = [p for p in filtered if p.categoria == categoria]

    return filtered
