MODEL = 'Qwen/Qwen3-0.6B'
REVISION = 'c1899de289a04d12100db370d81485cdf75e47ca'
SYSTEM = 'Извлеки подтвержденные факты из звонка. Ответь только JSON-массивом. Ключи факта: t (номер реплики), o (service/device/ticket/client/other), on (имя объекта), a (service_state/tariff/ticket_status/action/agreement), v (значение), p (1 или -1), from и to (метки дат). Метки: now, d-N, d+N, wd-:пн…вс, wd+:пн…вс, w-1, m-1, far. to=null для незакрытого факта. Не включай неподтвержденные предложения и отвергнутые догадки. Если фактов нет, ответь [].'
