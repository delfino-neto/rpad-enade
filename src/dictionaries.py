"""Semantic dictionaries mapping ENADE column codes, questionnaire items (Q1-Q81), and category labels."""

from __future__ import annotations

import textwrap

FEATURE_DESCRIPTIONS: dict[str, str] = {
    # Informações da IES
    "NU_ANO_ENADE": "Ano de realização do exame",
    "CO_IES": "Código único de identificação da IES",
    "NO_IES": "Nome da IES",
    "SG_IES": "Sigla da IES",
    "CO_MANTENEDORA_IES": "Código único de identificação da mantenedora",
    "NO_MANTENEDORA_IES": "Nome da mantenedora",
    "TP_CATEGORIA_ADMINISTRATIVA_IES": "Tipo da Categoria Administrativa da IES",
    "NO_CATEGORIA_ADMINISTRATIVA_IES": "Descrição da Categoria Administrativa da IES",
    "TP_ORGANIZACAO_ACADEMICA_IES": "Tipo da Organização Acadêmica da IES",
    "NO_ORGANIZACAO_ACADEMICA_IES": "Descrição da Organização Acadêmica da IES",
    "CO_REGIAO_IES": "Código do IBGE da Região Geográfica da IES (reitoria / sede administrativa)",
    "NO_REGIAO_IES": "Região do IBGE da unidade da IES (reitoria / sede administrativa)",
    "CO_UF_IES": "Código do IBGE da Unidade da Federação da IES (reitoria / sede administrativa)",
    "NO_UF_IES": "Nome do Estado ao qual pertence a IES",
    "SIGLA_UF_IES": "Sigla do Estado ao qual pertence a IES",
    "CO_MUNICIPIO_IES": "Código do IBGE do Município da IES (reitoria / sede administrativa)",
    "NO_MUNICIPIO_IES": "Nome do IBGE do Município da IES (reitoria / sede administrativa)",
    "IN_CAPITAL_IES": "Informa se a IES (reitoria / sede administrativa) está localizada na capital de um Estado",
    "CO_CATEGAD": "Código da categoria administrativa da IES de acordo com o e-MEC",
    "NO_CATEGAD": "Descrição da Categoria Administrativa da IES de acordo com o e-MEC",
    "CO_ORGACAD": "Código da organização acadêmica da IES de acordo com o e-MEC",
    "NO_ORGACAD": "Descrição da Organização Acadêmica da IES de acordo com o e-MEC",
    # Dados do Curso
    "CO_GRUPO": "Código da Área de enquadramento do curso no Enade",
    "NO_GRUPO": "Descrição da Área de enquadramento do curso no Enade",
    "CO_CURSO": "Código único de identificação do curso",
    "NO_CURSO": "Nome do curso",
    "CO_LOCAL_OFERTA": "Código do local de oferta",
    "NO_LOCAL_OFERTA": "Nome do local de oferta",
    "CO_CINE_ROTULO": (
        "Código de identificação do curso, conforme adaptação da Classificação "
        "Internacional Normalizada da Educação Cine/Unesco"
    ),
    "TP_GRAU_ACADEMICO": (
        "Tipo do grau acadêmico conferido ao aluno pela conclusão dos requisitos exigidos pelo curso"
    ),
    "NO_GRAU_ACADEMICO": (
        "Descrição do grau acadêmico conferido ao aluno pela conclusão dos requisitos exigidos pelo curso"
    ),
    "TP_MODALIDADE": "Tipo da modalidade de ensino do curso",
    "NO_MODALIDADE": "Descrição da modalidade de ensino do curso",
    "TP_NIVEL_ACADEMICO": "Tipo do nível acadêmico do curso",
    "NO_NIVEL_ACADEMICO": "Descrição do nível acadêmico do curso",
    "IN_GRATUITO": "Informa se o curso é gratuito",
    "NU_CARGA_HORARIA": "Carga horária mínima do curso",
    "CO_REGIAO_CURSO": "Código da região do IBGE de funcionamento do curso",
    "NO_REGIAO_CURSO": "Nome da região do IBGE de funcionamento do curso",
    "CO_UF_CURSO": "Código do IBGE da unidade da federação de funcionamento do curso",
    "NO_UF_CURSO": "Nome do IBGE da unidade da federação do local de oferta do curso",
    "SIGLA_UF_CURSO": "Sigla do IBGE da unidade da federação do local de oferta do curso",
    "CO_MUNIC_CURSO": "Código do IBGE do município de funcionamento do curso",
    "NO_MUNIC_CURSO": "Nome do IBGE do município do local de oferta do curso",
    "IN_CAPITAL_CURSO": "Informa se o local de oferta do curso presencial está localizado em capital de Estado",
    # Informações do Estudante
    "NU_IDADE": "Idade que o aluno completa no ano de referência do ENADE",
    "FAIXA_ETARIA": "Faixa etária do estudante (1 = até 17 anos até 14 = maior do que 65 anos)",
    "TP_SEXO": "Informa o sexo do aluno",
    "ANO_IN_GRAD": "Ano de início da graduação",
    # Tipos de Presença
    "TP_PRES": "Tipo de presença no Enade",
    "NO_PRES": "Descrição do Tipo de presença no Enade",
    # Notas
    "NT_GER": (
        "Nota bruta da prova - Média ponderada da formação geral (25%) e "
        "componente específico (75%) (valor de 0 a 100)"
    ),
    "NT_FG": (
        "Nota bruta na formação geral - Média ponderada da parte objetiva (60%) "
        "e discursiva (40%) na formação geral (valor de 0 a 100)"
    ),
    "NT_OBJ_FG": "Nota bruta na parte objetiva da formação geral (valor de 0 a 100)",
    "NT_DIS_FG": "Nota bruta na parte discursiva da formação geral (valor de 0 a 100)",
    "NT_FG_D1": (
        "Nota da questão 1 da parte discursiva da formação geral - Média ponderada "
        "de Língua Portuguesa (20%) e Conteúdo (80%) (valor de 0 a 100)"
    ),
    "NT_FG_D1_PT": "Nota de Língua Portuguesa da questão 1 da parte discursiva da formação geral (valor de 0 a 100)",
    "NT_FG_D1_CT": "Nota de Conteúdo da questão 1 da parte discursiva da formação geral (valor de 0 a 100)",
    "NT_FG_D2": (
        "Nota da questão 2 da parte discursiva na formação geral - Média ponderada "
        "de Língua Portuguesa (20%) e Conteúdo (80%) (valor de 0 a 100)"
    ),
    "NT_FG_D2_PT": "Nota de Língua Portuguesa da questão 2 da parte discursiva da formação geral (valor de 0 a 100)",
    "NT_FG_D2_CT": "Nota de Conteúdo da questão 2 da parte discursiva da formação geral (valor de 0 a 100)",
    "NT_CE": (
        "Nota bruta no componente específico - Média ponderada da parte objetiva (85%) "
        "e discursiva (15%) no componente específico (valor de 0 a 100)"
    ),
    "NT_OBJ_CE": "Nota bruta na parte objetiva do componente específico (valor de 0 a 100)",
    "NT_DIS_CE": "Nota bruta na parte discursiva do componente específico (valor de 0 a 100)",
    "NT_CE_D1": "Nota da questão 1 da parte discursiva do componente específico (valor de 0 a 100)",
    "NT_CE_D2": "Nota da questão 2 da parte discursiva do componente específico (valor de 0 a 100)",
    "NT_CE_D3": "Nota da questão 3 da parte discursiva do componente específico (valor de 0 a 100)",
}

QUESTIONNAIRE_QUESTIONS: dict[str, str] = {
    # Questionário do Estudante (Q1 a Q68)
    "Q1": "Qual o seu estado civil?",
    "Q2": "Qual é a sua cor ou raça?",
    "Q3": "Qual a sua nacionalidade?",
    "Q4": "Até que etapa de escolarização seu pai concluiu?",
    "Q5": "Até que etapa de escolarização sua mãe concluiu?",
    "Q6": "Onde e com quem você mora atualmente?",
    "Q7": (
        "Quantas pessoas da sua família moram com você? Considere seus pais, "
        "irmãos, cônjuge, filhos e outros parentes que moram na mesma casa com você."
    ),
    "Q8": "Qual a renda total de sua família, incluindo seus rendimentos?",
    "Q9": "Qual alternativa a seguir melhor descreve sua situação financeira (incluindo bolsas)?",
    "Q10": "Qual alternativa a seguir melhor descreve sua situação de trabalho (exceto estágio ou bolsas)?",
    "Q11": (
        "Que tipo de bolsa de estudos ou financiamento do curso você recebeu para custear "
        "todas ou a maior parte das mensalidades? No caso de haver mais de uma opção, "
        "marcar apenas a bolsa de maior duração."
    ),
    "Q12": (
        "Ao longo da sua trajetória acadêmica, você recebeu algum tipo de bolsa de permanência? "
        "No caso de haver mais de uma opção, marcar apenas a bolsa de maior duração."
    ),
    "Q13": (
        "Ao longo da sua trajetória acadêmica, você recebeu algum tipo de bolsa acadêmica? "
        "No caso de haver mais de uma opção, marcar apenas a bolsa de maior duração."
    ),
    "Q14": "Durante o curso de graduação, você participou de programas e ou atividades curriculares no exterior?",
    "Q15": "Seu ingresso no curso de graduação se deu por meio de políticas de ação afirmativa ou inclusão social?",
    "Q16": "Em que unidade da Federação você concluiu o ensino médio?",
    "Q17": "Em que tipo de escola você cursou o ensino médio?",
    "Q18": "Qual modalidade de ensino médio você concluiu?",
    "Q19": "Quem mais lhe incentivou a cursar a graduação?",
    "Q20": "Algum dos grupos abaixo foi determinante para você enfrentar dificuldades durante seu curso superior e conclui-lo?",
    "Q21": "Alguém em sua família concluiu um curso superior?",
    "Q22": "Excetuando-se os livros indicados na bibliografia do seu curso, quantos livros você leu neste ano?",
    "Q23": "Quantas horas por semana, aproximadamente, você dedicou aos estudos, excetuando as horas de aula?",
    "Q24": "Você teve oportunidade de aprendizado de idioma estrangeiro na Instituição?",
    "Q25": "Qual o principal motivo para você ter escolhido este curso?",
    "Q26": "Qual a principal razão para você ter escolhido a sua instituição de educação superior?",
    "Q27": "As disciplinas cursadas contribuíram para sua formação integral, como cidadão e profissional.",
    "Q28": "Os conteúdos abordados nas disciplinas do curso favoreceram sua atuação em estágios ou em atividades de iniciação profissional.",
    "Q29": "As metodologias de ensino utilizadas no curso desafiaram você a aprofundar conhecimentos e desenvolver competências reflexivas e críticas.",
    "Q30": "O curso propiciou experiências de aprendizagem inovadoras.",
    "Q31": "O curso contribuiu para o desenvolvimento da sua consciência ética para o exercício profissional.",
    "Q32": "No curso você teve oportunidade de aprender a trabalhar em equipe.",
    "Q33": "O curso possibilitou aumentar sua capacidade de reflexão e argumentação.",
    "Q34": "O curso promoveu o desenvolvimento da sua capacidade de pensar criticamente, analisar e refletir sobre soluções para problemas da sociedade.",
    "Q35": "O curso contribuiu para você ampliar sua capacidade de comunicação nas formas oral e escrita.",
    "Q36": "O curso contribuiu para o desenvolvimento da sua capacidade de aprender e atualizar-se permanentemente.",
    "Q37": "As relações professor-aluno ao longo do curso estimularam você a estudar e aprender.",
    "Q38": "Os planos de ensino apresentados pelos professores contribuíram para o desenvolvimento das atividades acadêmicas e para seus estudos.",
    "Q39": "As referências bibliográficas indicadas pelos professores nos planos de ensino contribuíram para seus estudos e aprendizagens.",
    "Q40": "Foram oferecidas oportunidades para os estudantes superarem problemas e dificuldades relacionados ao processo de formação.",
    "Q41": "A coordenação do curso esteve disponível para orientação acadêmica dos estudantes.",
    "Q42": "O curso exigiu de você organização e dedicação frequente aos estudos.",
    "Q43": "Foram oferecidas oportunidades para os estudantes participarem de programas, projetos ou atividades de extensão universitária.",
    "Q44": "Foram oferecidas oportunidades para os estudantes participarem de projetos de iniciação científica e de atividades que estimularam a investigação acadêmica.",
    "Q45": "O curso ofereceu condições para os estudantes participarem de eventos internos e/ou externos à instituição.",
    "Q46": "A instituição ofereceu oportunidades para os estudantes atuarem como representantes em órgãos colegiados.",
    "Q47": "O curso favoreceu a articulação do conhecimento teórico com atividades práticas.",
    "Q48": "As atividades práticas foram suficientes para relacionar os conteúdos do curso com a prática, contribuindo para sua formação profissional.",
    "Q49": "O curso propiciou acesso a conhecimentos atualizados e/ou contemporâneos em sua área de formação.",
    "Q50": "O estágio supervisionado proporcionou experiências diversificadas para a sua formação.",
    "Q51": "As atividades realizadas durante seu trabalho de conclusão de curso contribuíram para qualificar sua formação profissional.",
    "Q52": "Foram oferecidas oportunidades para os estudantes realizarem intercâmbios e/ou estágios no país.",
    "Q53": "Foram oferecidas oportunidades para os estudantes realizarem intercâmbios e/ou estágios fora do país.",
    "Q54": "Os estudantes participaram de avaliações periódicas do curso (disciplinas, atuação dos professores, infraestrutura).",
    "Q55": "As avaliações de aprendizagem realizadas durante o curso foram compatíveis com os conteúdos ou temas trabalhados pelos professores.",
    "Q56": "Os professores apresentaram disponibilidade para atender os estudantes fora do horário das aulas.",
    "Q57": "Os professores demonstraram domínio dos conteúdos abordados nas disciplinas.",
    "Q58": (
        "Os professores utilizaram tecnologias da informação e comunicação (TIC's) como estratégia "
        "de ensino (projetor, multimídia, laboratório de informática, ambiente virtual de aprendizagem)."
    ),
    "Q59": "A instituição dispôs de quantidade suficiente de funcionários para o apoio administrativo e acadêmico.",
    "Q60": "O curso disponibilizou monitores ou tutores para auxiliar os estudantes.",
    "Q61": "As condições de infraestrutura das salas de aula foram adequadas.",
    "Q62": "Os equipamentos e materiais disponíveis para as aulas práticas foram adequados para a quantidade de estudantes.",
    "Q63": "Os ambientes e equipamentos destinados às aulas práticas foram adequados ao curso.",
    "Q64": "A biblioteca dispôs das referências bibliográficas que os estudantes necessitaram.",
    "Q65": "A instituição contou com biblioteca virtual ou conferiu acesso a obras disponíveis em acervos virtuais.",
    "Q66": "As atividades acadêmicas desenvolvidas dentro e fora da sala de aula possibilitaram reflexão, convivência e respeito à diversidade.",
    "Q67": "A instituição promoveu atividades de cultura, de lazer e interação social.",
    "Q68": "A instituição dispôs de refeitório, cantina e banheiros em condições adequadas que atenderam as necessidades dos seus usuários.",
    # Licenciaturas (somente 2014 e 2017)
    "Q69": "Você pretende exercer o magistério após o término do curso?",
    "Q70": "Qual a principal razão para você ter escolhido a Licenciatura?",
    "Q71": "Você já tem experiência profissional no magistério, qual a forma de contrato? Assinale a alternativa mais relevante para você.",
    "Q72": "Se você tem experiência no magistério, em qual etapa/modalidade atuou? Assinale a alternativa mais relevante para você.",
    "Q73": "Em que instituição você realizou seu estágio curricular obrigatório? Assinale a alternativa mais relevante para você.",
    "Q74": "Em qual turno você realizou o estágio curricular obrigatório?",
    "Q75": "Em qual etapa/modalidade de ensino você realizou seu estágio curricular obrigatório? Assinale a alternativa mais relevante para você.",
    "Q76": "Quantas horas de estágio curricular obrigatório você integralizou?",
    "Q77": "Onde você pretende atuar daqui a cinco anos?",
    "Q78": "A fundamentação teórica oferecida no curso de Licenciatura foi suficiente para sua compreensão sobre a educação escolar e sua preparação para o exercício da docência?",
    "Q79": "Você vivenciou, durante o curso de graduação, experiências pedagógicas que gostaria de proporcionar aos seus futuros alunos?",
    "Q80": "No decorrer do estágio curricular obrigatório, você teve suficiente orientação e supervisão de professores do seu curso?",
    "Q81": "No decorrer do estágio curricular obrigatório, você teve adequado acompanhamento de um ou mais professores da instituição em que estagiou?",
}

SHORT_FEATURE_LABELS: dict[str, str] = {
    "TP_CATEGORIA_ADMINISTRATIVA_IES": "Categoria Adm. IES",
    "TP_ORGANIZACAO_ACADEMICA_IES": "Organização Acadêmica IES",
    "TP_MODALIDADE": "Modalidade",
    "IN_GRATUITO": "Curso Gratuito",
    "NU_CARGA_HORARIA": "Carga Horária do Curso",
    "CO_REGIAO_CURSO": "Região do Curso",
    "SIGLA_UF_CURSO": "UF do Curso",
    "IN_CAPITAL_CURSO": "Curso na Capital",
    "NU_IDADE": "Idade do Estudante",
    "ANO_IN_GRAD": "Ano de Início da Graduação",
    "TP_SEXO": "Sexo",
    "Q1": "Estado civil (Q1)",
    "Q2": "Cor/raça (Q2)",
    "Q3": "Nacionalidade (Q3)",
    "Q4": "Escolaridade do pai (Q4)",
    "Q5": "Escolaridade da mãe (Q5)",
    "Q6": "Moradia atual (Q6)",
    "Q7": "Pessoas na residência (Q7)",
    "Q8": "Renda familiar (Q8)",
    "Q9": "Situação financeira (Q9)",
    "Q10": "Situação de trabalho (Q10)",
    "Q11": "Bolsa/financiamento (Q11)",
    "Q12": "Bolsa permanência (Q12)",
    "Q13": "Bolsa acadêmica (Q13)",
    "Q14": "Intercâmbio/exterior (Q14)",
    "Q15": "Ação afirmativa/cotas (Q15)",
    "Q16": "UF do Ensino Médio (Q16)",
    "Q17": "Escola no Ensino Médio (Q17)",
    "Q18": "Modalidade do Ensino Médio (Q18)",
    "Q19": "Principal incentivo (Q19)",
    "Q20": "Apoio nas dificuldades (Q20)",
    "Q21": "Familiar com superior (Q21)",
    "Q22": "Livros lidos no ano (Q22)",
    "Q23": "Horas de estudo/semana (Q23)",
    "Q24": "Idioma estrangeiro na IES (Q24)",
    "Q25": "Motivo escolha do curso (Q25)",
    "Q26": "Razão escolha da IES (Q26)",
    "Q27": "Formação integral (Q27)",
    "Q43": "Extensão universitária (Q43)",
    "Q44": "Iniciação científica (Q44)",
    "Q45": "Participação em eventos (Q45)",
    "Q46": "Representação colegiada (Q46)",
    "Q50": "Estágio supervisionado (Q50)",
    "Q53": "Intercâmbio exterior (Q53)",
    "Q58": "Uso de TICs pelos docentes (Q58)",
    "Q60": "Monitores e tutores (Q60)",
    "Q61": "Infraestrutura de salas (Q61)",
    "Q68": "Refeitório/cantina/banheiros (Q68)",
}

CATEGORY_LABELS: dict[str, dict[str, str]] = {
    "TP_CATEGORIA_ADMINISTRATIVA_IES": {
        "1": "Pública Federal",
        "2": "Pública Estadual",
        "3": "Pública Municipal",
        "4": "Privada c/ fins lucrativos",
        "5": "Privada s/ fins lucrativos",
        "6": "Privada particular",
        "7": "Especial",
        "8": "Privada comunitária",
        "9": "Privada confessional",
    },
    "TP_ORGANIZACAO_ACADEMICA_IES": {
        "1": "Universidade",
        "2": "Centro Universitário",
        "3": "Faculdade",
        "4": "Instituto Federal (IF)",
        "5": "CEFET",
    },
    "IN_GRATUITO": {
        "0": "Não (Pago)",
        "1": "Sim (Gratuito)",
    },
    "TP_MODALIDADE": {
        "0": "EaD",
        "1": "Presencial",
        "9": "Inexistente",
    },
    "CO_REGIAO_CURSO": {
        "1": "Norte",
        "2": "Nordeste",
        "3": "Sudeste",
        "4": "Sul",
        "5": "Centro-Oeste",
    },
    "IN_CAPITAL_CURSO": {
        "0": "Não (Interior)",
        "1": "Sim (Capital)",
        "2": "Não aplicável (EaD)",
    },
    "TP_SEXO": {
        "F": "Feminino",
        "M": "Masculino",
        "N": "Não informado",
    },
    "Q1": {
        "A": "Solteiro(a)",
        "B": "Casado(a)",
        "C": "Separado(a)/divorciado(a)",
        "D": "Viúvo(a)",
        "E": "Outro",
    },
    "Q2": {
        "A": "Branca",
        "B": "Preta",
        "C": "Amarela",
        "D": "Parda",
        "E": "Indígena",
        "F": "Não quero declarar",
    },
    "Q4": {
        "A": "Nenhuma",
        "B": "Fundamental (1º ao 5º)",
        "C": "Fundamental (6º ao 9º)",
        "D": "Ensino Médio",
        "E": "Superior (Graduação)",
        "F": "Pós-graduação",
    },
    "Q5": {
        "A": "Nenhuma",
        "B": "Fundamental (1º ao 5º)",
        "C": "Fundamental (6º ao 9º)",
        "D": "Ensino Médio",
        "E": "Superior (Graduação)",
        "F": "Pós-graduação",
    },
    "Q8": {
        "A": "Até 1,5 SM",
        "B": "1,5 a 3 SM",
        "C": "3 a 4,5 SM",
        "D": "4,5 a 6 SM",
        "E": "6 a 10 SM",
        "F": "10 a 30 SM",
        "G": "Acima de 30 SM",
    },
    "Q10": {
        "A": "Não trabalha",
        "B": "Trabalha eventualmente",
        "C": "Até 20h semanais",
        "D": "21h a 39h semanais",
        "E": "40h semanais ou mais",
    },
    "Q11": {
        "A": "Nenhum (curso gratuito)",
        "B": "Nenhum (curso pago)",
        "C": "ProUni integral",
        "D": "ProUni parcial",
        "E": "FIES",
        "F": "ProUni parcial + FIES",
        "G": "Bolsa gov. estadual/mun.",
        "H": "Bolsa da própria IES",
        "I": "Bolsa de outra entidade",
        "J": "Financiamento da IES",
        "K": "Financiamento bancário",
    },
    "Q12": {
        "A": "Nenhum",
        "B": "Auxílio moradia",
        "C": "Auxílio alimentação",
        "D": "Moradia e alimentação",
        "E": "Auxílio permanência",
        "F": "Outro auxílio",
    },
    "Q15": {
        "A": "Não",
        "B": "Sim (étnico-racial)",
        "C": "Sim (renda)",
        "D": "Sim (escola pública/bolsa)",
        "E": "Sim (critérios combinados)",
        "F": "Sim (outro critério)",
    },
    "Q17": {
        "A": "Todo em escola pública",
        "B": "Todo em escola privada",
        "C": "Todo no exterior",
        "D": "Maior parte em pública",
        "E": "Maior parte em privada",
        "F": "Brasil e exterior",
        "G": "Metade pública / privada",
    },
    "Q21": {
        "A": "Sim",
        "B": "Não",
    },
    "Q23": {
        "A": "Nenhuma (só aulas)",
        "B": "1 a 3 horas",
        "C": "4 a 7 horas",
        "D": "8 a 12 horas",
        "E": "Mais de 12 horas",
    },
    "Q13": {
        "A": "Nenhuma",
        "B": "Iniciação científica",
        "C": "Extensão",
        "D": "Monitoria / tutoria",
        "E": "PET",
        "F": "Outra bolsa acadêmica",
    },
    "Q14": {
        "A": "Não participou",
        "B": "Ciência sem Fronteiras",
        "C": "Intercâmbio Gov. Federal",
        "D": "Intercâmbio Gov. Estadual",
        "E": "Intercâmbio da IES",
        "F": "Outro intercâmbio",
    },
    "Q22": {
        "A": "Nenhum",
        "B": "1 ou 2 livros",
        "C": "3 a 5 livros",
        "D": "6 a 8 livros",
        "E": "Mais de 8 livros",
    },
    "Q25": {
        "A": "Mercado de trabalho",
        "B": "Influência familiar",
        "C": "Valorização profissional",
        "D": "Prestígio social",
        "E": "Vocação",
        "F": "Modalidade EaD",
        "G": "Baixa concorrência",
        "H": "Outro motivo",
    },
    "Q26": {
        "A": "Gratuidade",
        "B": "Preço da mensalidade",
        "C": "Proximidade residência",
        "D": "Proximidade trabalho",
        "E": "Facilidade de acesso",
        "F": "Qualidade / reputação",
        "G": "Única aprovação",
        "H": "Possibilidade de bolsa",
        "I": "Outro motivo",
    },
    "Q3": {
        "A": "Brasileira",
        "B": "Brasileira naturalizada",
        "C": "Estrangeira",
    },
    "Q6": {
        "A": "Sozinho(a)",
        "B": "Com pais/parentes",
        "C": "Com cônjuge/filhos",
        "D": "Com outras pessoas / república",
        "E": "Alojamento universitário",
        "F": "Outro tipo de habitação",
    },
    "Q7": {
        "A": "Nenhuma",
        "B": "Uma",
        "C": "Duas",
        "D": "Três",
        "E": "Quatro",
        "F": "Cinco",
        "G": "Seis",
        "H": "Sete ou mais",
    },
    "Q9": {
        "A": "Sem renda (prog. governamental)",
        "B": "Sem renda (família financia)",
        "C": "Com renda + ajuda da família",
        "D": "Com renda (independente)",
        "E": "Contribui c/ sustento familiar",
        "F": "Principal responsável familiar",
    },
    "Q18": {
        "A": "Ensino médio tradicional",
        "B": "Técnico profissionalizante",
        "C": "Magistério (Normal)",
        "D": "EJA / Supletivo",
        "E": "Outra modalidade",
    },
    "Q19": {
        "A": "Ninguém",
        "B": "Pais",
        "C": "Outros familiares",
        "D": "Professores",
        "E": "Líder religioso",
        "F": "Colegas / Amigos",
        "G": "Outras pessoas",
    },
    "Q20": {
        "A": "Não teve dificuldade",
        "B": "Não recebeu apoio",
        "C": "Pais",
        "D": "Avós",
        "E": "Irmãos/primos/tios",
        "F": "Líder religioso",
        "G": "Colegas/amigos do curso",
        "H": "Professores do curso",
        "I": "Apoio estudantil da IES",
        "J": "Colegas de trabalho",
        "K": "Outro grupo",
    },
    "Q24": {
        "A": "Sim (presencial)",
        "B": "Sim (semipresencial)",
        "C": "Sim (presencial + semipres.)",
        "D": "Sim (a distância)",
        "E": "Não",
    },
}

LIKERT_6_LABELS: dict[str, str] = {
    "1": "Discordo totalmente",
    "2": "Discordo",
    "3": "Discordo parcialmente",
    "4": "Concordo parcialmente",
    "5": "Concordo",
    "6": "Concordo totalmente",
}

for _q_num in range(27, 69):
    CATEGORY_LABELS[f"Q{_q_num}"] = LIKERT_6_LABELS

LEAKAGE_SCORE_COLUMNS: tuple[str, ...] = (
    "NT_GER",
    "NT_FG",
    "NT_OBJ_FG",
    "NT_DIS_FG",
    "NT_FG_D1",
    "NT_FG_D1_PT",
    "NT_FG_D1_CT",
    "NT_FG_D2",
    "NT_FG_D2_PT",
    "NT_FG_D2_CT",
    "NT_CE",
    "NT_OBJ_CE",
    "NT_DIS_CE",
    "NT_CE_D1",
    "NT_CE_D2",
    "NT_CE_D3",
)


def normalize_category_code(raw_value: object) -> str:
    """Convert numeric or string category codes into clean canonical strings (e.g. 1.0 -> '1')."""
    text = str(raw_value).strip()
    if text.endswith(".0"):
        return text[:-2]
    return text


def get_column_description(column_name: str) -> str:
    """Return the Portuguese semantic description for a dataset column or question code."""
    normalized = column_name.upper()
    if normalized in QUESTIONNAIRE_QUESTIONS:
        return QUESTIONNAIRE_QUESTIONS[normalized]
    if normalized in FEATURE_DESCRIPTIONS:
        return FEATURE_DESCRIPTIONS[normalized]
    return column_name


def get_short_feature_label(column_name: str) -> str:
    """Return a concise Portuguese label for charts and tables."""
    normalized = column_name.upper()
    return SHORT_FEATURE_LABELS.get(normalized, normalized)


def format_category_label(column_name: str, raw_value: object, include_code: bool = True) -> str:
    """Translate a raw category code into a human-readable Portuguese label."""
    code = normalize_category_code(raw_value)
    column_map = CATEGORY_LABELS.get(column_name.upper(), {})
    label = column_map.get(code)
    if label is None:
        return code
    return f"{code} — {label}" if include_code else label


def format_plotly_title(column_name: str, line_width: int = 85) -> str:
    """Build a multi-line HTML title combining column code and its semantic description."""
    normalized = column_name.upper()
    description = get_column_description(normalized)
    if description == normalized:
        return f"<b>{normalized}</b>"
    wrapped = "<br>".join(textwrap.wrap(description, width=line_width))
    return f"<b>{normalized}</b> — {wrapped}"


def format_encoded_feature_name(encoded_name: str) -> str:
    """Convert ColumnTransformer output names (e.g. 'nom__Q11_C') into readable Portuguese labels."""
    clean_name = encoded_name.split("__", maxsplit=1)[-1]
    upper_name = clean_name.upper()
    if upper_name in SHORT_FEATURE_LABELS or upper_name in FEATURE_DESCRIPTIONS or upper_name in QUESTIONNAIRE_QUESTIONS:
        return get_short_feature_label(upper_name)

    for col_code in sorted(CATEGORY_LABELS.keys(), key=len, reverse=True):
        prefix = f"{col_code}_"
        if upper_name.startswith(prefix):
            raw_cat = clean_name[len(prefix) :]
            cat_label = format_category_label(col_code, raw_cat, include_code=False)
            return f"{get_short_feature_label(col_code)}: {cat_label}"

    return clean_name
